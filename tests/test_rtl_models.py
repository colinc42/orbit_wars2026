"""Unit and integration tests for Pieces 1 & 2 (`LSTM_World_Model.py` + `rtl_modules.py`)."""

import numpy as np
import pytest
import torch

from conftest import REPLAY_ROOT, read_index
from functions.dataset import _load_game_bundle
from functions.features import GLOBAL_FEATS, N_SLOTS, PLANET_FEATS
from LSTM_World_Model import (
    D_ACTION,
    RTL_HORIZONS,
    ActionEncoder,
    SelfRefWorldModel,
    make_anchor_sample,
    world_model_loss,
)
from rtl_encoder import D_DREAM, D_GLOBAL, D_LOCAL, MemoryCompressor, SensoryEncoder
from rtl_modules import (
    ConfidenceCritic,
    PowerCritic,
    RTLActionProposer,
    confidence_critic_loss,
    confidence_targets,
    make_corrupted_rollouts,
    power_critic_loss,
    proposer_loss,
    select_candidate,
)


def _fake_batch(B=6, n_real=18):
    pmask = torch.zeros(B, N_SLOTS, dtype=torch.bool)
    pmask[:, :n_real] = True
    planets = torch.rand(B, N_SLOTS, PLANET_FEATS) * 0.2
    planets[:, :, :2] = torch.rand(B, N_SLOTS, 2) * 1.8 - 0.9
    planets[:, :, 7] = 0.5
    planets[:, :, 11:16] = 0.0
    owners = torch.randint(0, 5, (B, N_SLOTS, 1))
    planets[:, :, 11:16].scatter_(-1, owners, 1.0)
    planets = planets * pmask.unsqueeze(-1)

    owned = torch.zeros(B, N_SLOTS, dtype=torch.bool)
    owned[:, :5] = True
    launched = torch.zeros(B, N_SLOTS)
    launched[:, 0] = 1.0
    launched[:, 2] = 1.0
    target_slot = torch.full((B, N_SLOTS), -1, dtype=torch.long)
    target_slot[:, 0] = 7
    target_slot[:, 2] = 9
    launch_frac = torch.zeros(B, N_SLOTS)
    launch_frac[:, 0] = 0.5
    launch_frac[:, 2] = 0.7

    return {
        "planets": planets,
        "pmask": pmask,
        "global": torch.randn(B, GLOBAL_FEATS) * 0.2,
        "win": torch.randint(0, 2, (B,), dtype=torch.float32),
        "future_share": torch.rand(B),
        "owned_mask": owned,
        "launched": launched,
        "launch_frac": launch_frac,
        "target_slot": target_slot,
    }


def test_action_encoder_and_selfref_world_model():
    torch.manual_seed(0)
    B, H = 4, len(RTL_HORIZONS)
    batch = _fake_batch(B=B)

    enc = SensoryEncoder().eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    comp = MemoryCompressor()
    act_enc = ActionEncoder()
    wm = SelfRefWorldModel()
    pc = PowerCritic().eval()

    with torch.no_grad():
        z_local, z_global = enc(batch)
    z_dream_0, _ = comp(z_local, z_global, batch["pmask"])

    # 1. Batched replay encoding + variable-length split-plan encoding
    a_0 = act_enc(z_local, batch["launched"] > 0.5, batch["target_slot"], batch["launch_frac"])
    assert a_0.shape == (B, D_ACTION)

    plans = [[], [(0, 7, 0.5)], [(0, 7, 0.45), (0, 8, 0.45)]]  # includes split-expansion!
    a_plans = act_enc.encode_plans(z_local[:1], plans)
    assert a_plans.shape == (3, D_ACTION)
    assert not torch.allclose(a_plans[0], a_plans[1])
    assert not torch.allclose(a_plans[1], a_plans[2])

    # 2. World model multi-horizon autoregressive rollout
    pred = wm(z_dream_0, a_0)
    assert pred["z_hats"].shape == (B, H, D_DREAM)
    assert pred["a_hats"].shape == (B, H, D_ACTION)
    assert pred["z_seq"].shape == (B, H + 1, D_DREAM)
    assert pred["a_seq"].shape == (B, H + 1, D_ACTION)

    # Action sensitivity check: HOLD vs active launch must change imagined future
    a_hold = act_enc(z_local, torch.zeros_like(batch["owned_mask"]), batch["target_slot"], batch["launch_frac"])
    pred_hold = wm(z_dream_0, a_hold)
    assert (pred["z_hats"] - pred_hold["z_hats"]).abs().max().item() > 1e-4

    # 3. Loss & backward pass (frozen encoder receives zero grads)
    z_true = torch.randn(B, H, D_DREAM)
    a_true = torch.randn(B, H, D_ACTION)
    valid = torch.ones(B, H, dtype=torch.bool)
    valid[:, -1] = False
    loss, metrics = world_model_loss(pred, z_dream_0, z_true, a_true, valid, power_critic=pc)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in enc.parameters())
    assert wm.z_delta_head[0].weight.grad is not None


def test_proposer_dual_critics_and_confidence_selection():
    torch.manual_seed(1)
    B, H = 6, len(RTL_HORIZONS)
    batch = _fake_batch(B=B)

    enc = SensoryEncoder().eval()
    comp = MemoryCompressor()
    act_enc = ActionEncoder()
    wm = SelfRefWorldModel()
    proposer = RTLActionProposer()
    pc = PowerCritic()
    cc = ConfidenceCritic()

    with torch.no_grad():
        z_local, z_global = enc(batch)
    z_dream, _ = comp(z_local, z_global, batch["pmask"])
    a_0 = act_enc(z_local, batch["launched"] > 0.5, batch["target_slot"], batch["launch_frac"])

    # 1. Proposer loss with intent_dropout=0.5 trains both fresh + intent-conditioned modes
    p_loss, p_metrics = proposer_loss(proposer, z_local, z_dream, batch, intent_vec=a_0.detach(), intent_dropout=0.5)
    assert torch.isfinite(p_loss)
    p_loss.backward()

    # 2. Candidate generation including carried-over winning + runner-up intents
    pred_single = wm(z_dream[:1].detach(), a_0[:1].detach())
    carried = [pred_single["a_hats"][0, 0], a_0[1].detach()]
    cands = proposer.propose_candidates(
        z_local[:1],
        z_dream[:1].detach(),
        batch["pmask"][:1],
        owned_idx=[0, 1, 2, 3, 4],
        carried_intents=carried,
        n_candidates=16,
        rng=np.random.default_rng(7),
    )
    assert 2 <= len(cands) <= 16
    assert cands[0] == []  # HOLD always present

    # 3. Sequence PowerCritic & ConfidenceCritic
    pred = wm(z_dream.detach(), a_0.detach())
    valid = torch.ones(B, H, dtype=torch.bool)
    seq_mask = torch.ones(B, H + 1, dtype=torch.bool)
    pc_loss, pc_m = power_critic_loss(pc, pred["z_seq"].detach(), batch["win"], batch["future_share"], valid_mask=seq_mask)
    assert torch.isfinite(pc_loss)
    pc_loss.backward()

    z_true = pred["z_hats"].detach() + 0.1 * torch.randn_like(pred["z_hats"])
    c_true = confidence_targets(pred["z_hats"], z_true)
    z_bad, a_bad, c_bad = make_corrupted_rollouts(pred["z_seq"], pred["a_seq"])
    z_all = torch.cat([pred["z_seq"].detach(), z_bad], dim=0)
    a_all = torch.cat([pred["a_seq"].detach(), a_bad], dim=0)
    c_all = torch.cat([c_true, c_bad], dim=0)
    v_all = torch.cat([valid, valid], dim=0)
    cc_loss, cc_m = confidence_critic_loss(cc, z_all, a_all, c_all, v_all)
    assert torch.isfinite(cc_loss)
    cc_loss.backward()

    # 4. Log-confidence risk-aware selection must reject high-power hallucination (low conf) in favor of solid move
    power = torch.tensor([0.80, 0.55, -0.20])
    conf = torch.tensor([0.10, 0.90, 0.95])
    # Utilities at beta=0.20: cand0 = 0.80 + 0.20*ln(0.10) = 0.339; cand1 = 0.55 + 0.20*ln(0.90) = 0.529 -> cand1 wins!
    chosen, runner_up, util, probs = select_candidate(power, conf, beta=0.20, deterministic=True)
    assert chosen == 1 and runner_up == 0
    assert util[1] > util[0]

    # Stochastic sampling respects nucleus top-p and returns valid probs
    chosen_s, ru_s, _, probs_s = select_candidate(power, conf, beta=0.20, temp=0.10, top_p=0.90, rng=np.random.default_rng(0))
    assert chosen_s in (0, 1) and ru_s is not None and ru_s != chosen_s
    assert abs(float(probs_s.sum()) - 1.0) < 1e-5


@pytest.mark.replays
def test_make_anchor_sample_on_real_replay():
    rows = read_index()
    if not rows:
        pytest.skip("no replays in replay_memory")
    game, fc, targets = _load_game_bundle(REPLAY_ROOT, rows[0]["file"], include_targets=True)
    sample = make_anchor_sample(game, fc, targets, t=5, player=0, horizons=RTL_HORIZONS)
    H = len(RTL_HORIZONS)
    assert sample["planets"].shape == (N_SLOTS, PLANET_FEATS)
    assert sample["fut_planets"].shape == (H, N_SLOTS, PLANET_FEATS)
    assert sample["fut_pmask"].shape == (H, N_SLOTS)
    assert sample["fut_global"].shape == (H, GLOBAL_FEATS)
    assert sample["fut_valid"].shape == (H,)
    assert sample["fut_launched"].shape == (H, N_SLOTS)
    assert sample["fut_target_slot"].shape == (H, N_SLOTS)
    assert sample["fut_launch_frac"].shape == (H, N_SLOTS)
