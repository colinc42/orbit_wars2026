"""Unit tests for `RTLBrain`, `RTLAgent`, `EpisodicMemoryBank`, and `realtime.py` sleep/reconsolidation."""

import numpy as np
import torch
from torch.nn import functional as F

from conftest import REPLAY_ROOT, read_index
from functions.dataset import _load_game_bundle
from functions.fastsim import FastGame
from LSTM_World_Model import D_ACTION, RTL_HORIZONS, ActionEncoder, SelfRefWorldModel
from realtime import _cognitive_gradient_step, _make_optimizer, _rem_dream_step
from RTL_Agent import EpisodicMemoryBank, RTLAgent, RTLBrain
from rtl_encoder import (
    D_DREAM,
    D_GLOBAL,
    D_LOCAL,
    ConceptAxes,
    DreamDecoder,
    MemoryCompressor,
    SensoryEncoder,
)
from rtl_modules import ConfidenceCritic, PowerCritic, RTLActionProposer


def _make_tiny_brain():
    enc = SensoryEncoder()
    brain = RTLBrain(
        sensory=enc,
        compressor=MemoryCompressor(),
        decoder=DreamDecoder(),
        concept_axes=ConceptAxes(),
        action_encoder=ActionEncoder(),
        world_model=SelfRefWorldModel(),
        proposer=RTLActionProposer(),
        power_critic=PowerCritic(),
        confidence_critic=ConfidenceCritic(),
    )
    return brain


def test_rtl_brain_checkpoint_anchor_and_live_agent(tmp_path):
    torch.manual_seed(0)
    brain = _make_tiny_brain()

    # Save sensory + unified checkpoint and reload cleanly
    s_path = tmp_path / "sensory.pt"
    b_path = tmp_path / "bootstrap.pt"
    torch.save({"config": brain.sensory.config, "encoder": brain.sensory.state_dict()}, s_path)
    brain.sensory_path = str(s_path)
    torch.save(brain.pack_state(), b_path)

    loaded = RTLBrain.from_checkpoint(b_path, sensory_path=s_path, device="cpu")
    anchor = loaded.snapshot_anchor()
    assert loaded.anchor_penalty(anchor).item() == 0.0

    # Elastic anchor penalty becomes positive when weights move, and EMA pulls anchor closer
    with torch.no_grad():
        next(loaded.compressor.parameters()).add_(0.5)
    pen_before = loaded.anchor_penalty(anchor).item()
    assert pen_before > 0.0
    loaded.consolidate_anchor(anchor, ema_decay=0.5)
    assert loaded.anchor_penalty(anchor).item() < pen_before

    # Run 5 live game turns and verify carried-over top-2 intentions & diagnostics
    agent = RTLAgent(loaded, n_players=2, n_candidates=6, carry_runner_up=True, device="cpu", seed=1)
    game = FastGame(n_players=2, seed=42)
    for _ in range(5):
        if game.done:
            break
        moves = agent(game.observation(0), game.env.configuration)
        assert isinstance(moves, list)
        game.step([moves, []])
    assert game.step_count == 5
    assert len(agent.carried_intents) in (1, 2)
    assert agent.carried_intents[0].shape == (D_ACTION,)
    assert "conf" in agent.last_diag and 0.0 <= agent.last_diag["conf"] <= 1.0


def test_episodic_memory_exact_topk_reconsolidation_merge_and_prune(tmp_path):
    torch.manual_seed(2)
    rows = read_index()
    assert rows, "Need at least one replay in replay_memory/"
    gfile = rows[0]["file"]
    game, fc, targets = _load_game_bundle(REPLAY_ROOT, gfile, include_targets=True)
    T = len(game)

    bank = EpisodicMemoryBank(REPLAY_ROOT, d_dream=D_DREAM, max_memories=60, device="cpu")
    # Insert 50 random orthogonal-ish unit keys + 1 exact "needle" key at index 50
    M = 50
    rand_keys = F.normalize(torch.randn(M, D_DREAM), dim=-1).to(torch.float16)
    ptrs = [(gfile, (i * 3) % max(T - 2, 1), 0) for i in range(M)]
    imps = [1.0] * M
    bank._append_raw(rand_keys, ptrs, imps, step=0)

    needle = F.normalize(torch.randn(1, D_DREAM), dim=-1)
    # Make sure needle is very far from rand_keys by placing a distinct spike
    needle_vec = torch.zeros(1, D_DREAM)
    needle_vec[0, :4] = 1.0
    needle = F.normalize(needle_vec, dim=-1)
    bank._append_raw(needle.to(torch.float16), [(gfile, min(5, T - 2), 0)], [2.0], step=0)
    needle_idx = len(bank) - 1

    # Exact global top-4 MUST retrieve the rare needle every single time!
    idxs, batch = bank.query(needle, batch_size=8, n_exact=4, n_stochastic=2, step=10, rng=np.random.default_rng(0))
    assert needle_idx in idxs, f"Exact top-K missed rare needle {needle_idx}: got {idxs}"
    assert batch is not None and batch["planets"].shape[0] == len(idxs)
    assert bank.hits[needle_idx] == 2  # initial 1 + 1 recall

    # Reconsolidation-on-recall overwrites the stored key
    new_key = F.normalize(torch.randn(len(idxs), D_DREAM), dim=-1)
    bank.reconsolidate(idxs, new_key, step=11)
    pos = idxs.index(needle_idx)
    assert torch.allclose(bank.keys[needle_idx].float(), new_key[pos].to(torch.float16).float(), atol=1e-3)
    assert bank.last_seen[needle_idx] == 11

    # Prototype merging + synaptic pruning when ingesting beyond max_memories=60
    brain = _make_tiny_brain()
    n_add, n_merge, n_prune, recent_keys = bank.ingest_game(
        brain, gfile, (game, fc, targets), hero_seat=0, row=rows[0], step=20, stride=4, merge_thresh=0.985
    )
    assert len(bank) <= bank.max_memories
    # Re-ingesting the EXACT same game must trigger prototype merges!
    n_add2, n_merge2, _, _ = bank.ingest_game(
        brain, gfile, (game, fc, targets), hero_seat=0, row=rows[0], step=25, stride=4, merge_thresh=0.985
    )
    assert n_merge2 > 0, "Expected near-identical re-ingested turns to prototype-merge!"

    # Sleep reconsolidation sweep refreshes both stale + adjacent memories
    refreshed = bank.sleep_reconsolidate_sweep(brain, step=50, recent_keys=recent_keys, n_stale=8, n_adjacent=8)
    assert refreshed > 0

    # Cognitive step + REM dream step run cleanly on CPU
    opt = _make_optimizer(brain, lr=5e-4)
    anchor = brain.snapshot_anchor()
    lv, fresh_zd = _cognitive_gradient_step(brain, opt, batch, anchor)
    assert lv is not None and np.isfinite(lv) and fresh_zd.shape == (len(idxs), D_DREAM)
    rem_lv = _rem_dream_step(brain, opt, batch, anchor)
    assert rem_lv is not None and np.isfinite(rem_lv)

    # Save & reload memory bank
    mpath = tmp_path / "mem.pt"
    bank.save(mpath)
    bank2 = EpisodicMemoryBank(REPLAY_ROOT, d_dream=D_DREAM, max_memories=60, device="cpu")
    assert bank2.load(mpath) and len(bank2) == len(bank)
