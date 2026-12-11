"""Real-Time Learning ("Life Loop") for the Self-Referential RTL Agent.

Lives and learns one game at a time inside a continuous life cycle:

    [Birth from checkpoints/rtl_bootstrap.pt  OR  Resume checkpoints/rtl_agent.pt]
          |
          v
    For each game in the agent's life:
      1. Setup game + opponent(s) + rotate hero seat + reset per-game carried intents
      2. Live turn loop (t = 0 .. T-1):
           a. Pack live observation -> canonical tensors
           b. Encode via frozen SensoryEncoder + plastic MemoryCompressor -> z_dream (1, 256)
           c. Exact global top-K + stochastic near-neighbor + rehearsal query in EpisodicMemoryBank
           d. High-LR elastic-anchored real-time gradient step + RECONSOLIDATION-ON-RECALL
           e. Risk-aware Dual-Critic dreaming selection (carrying winning + runner-up `a_hat_1`)
           f. Step opponents + simulator + Recorder
      3. Save completed game to replay_memory/ (forecast + action_targets precomputed)
      4. 4-Stage Sleep Consolidation:
           - NREM Replay (70% new game w/ winner-POV policy + 30% bank rehearsal)
           - REM Perturbed Dreaming (concept-axis & counterfactual noise -> ConfidenceCritic)
           - Prototype Merging + Smart Reconsolidation Sweep (high-value stale + adjacent) + Pruning
           - Slow Neocortical Anchor Consolidation (EMA pull toward post-sleep weights)
      5. Atomically overwrite the single rolling checkpoint (`checkpoints/rtl_agent.pt`)

Examples:
    # Safe dry-run (does not append to replay_memory/):
    .venv\\Scripts\\python realtime.py --games 4 --opponents starter,economist --no-save-replays --checkpoint checkpoints/rtl_dryrun.pt

    # Real life session against diverse strong opponents:
    .venv\\Scripts\\python realtime.py --games 20 --opponents economist,lead-sniper,subham_v14,subham_v16,mors_v45
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.dataset import _load_game_bundle, collate
from functions.fastsim import FastGame, as_callable
from functions.features import obs_to_tokens, start_turns
from functions.generate_custom_replays import (
    CKPT_DIR as PLANNER_CKPT_DIR,
    GRAPH_CKPT_DIR,
    NEURAL_SPECS,
    build_agent,
)
from functions.replay import (
    FORMAT_VERSION,
    Recorder,
    Replay,
    append_replay,
    next_replay_index,
    save_replay,
    scramble_start,
)
from functions.sim import P_ID, P_OWNER, P_SHIPS
from functions.targeting import TargetSolver
from LSTM_World_Model import RTL_HORIZONS, make_anchor_sample, world_model_loss
from RTL_Agent import (
    DEFAULT_BOOTSTRAP_CKPT,
    DEFAULT_LIFE_CKPT,
    EpisodicMemoryBank,
    RTLAgent,
    RTLBrain,
    propose_reflex_plans,
)
from rtl_encoder import dream_grounding_loss
from rtl_modules import (
    compute_rl_power_target,
    confidence_critic_loss,
    confidence_targets,
    make_corrupted_rollouts,
    power_critic_loss,
    proposer_loss,
)
from train_rtl_bootstrap import compress_future, encode_anchor_batch, encode_future_actions

DEFAULT_REPLAYS = ROOT / "replay_memory"
DEFAULT_MEMORY_INDEX = ROOT / "checkpoints" / "rtl_memory_index.pt"
DEFAULT_OPPONENTS = "economist,comet-chaser,lead-sniper,subham_v14,subham_v16"


# =============================================================================
# 1. Live Observation <-> Tensors & Cerebellum Action Conversion
# =============================================================================

def obs_to_tensors(obs, n_players, turns, device):
    """Convert a live Kaggle observation into canonical batched PyTorch tensors."""
    player = int(obs["player"] if isinstance(obs, dict) else obs.player)
    raw_planets = obs["planets"] if isinstance(obs, dict) else obs.planets

    toks = obs_to_tokens(obs, n_players, turns=turns)
    planets_np = toks["planets"]                                               # (44, 146) float32
    pmask_np = toks["pmask"]                                                   # (44,) bool
    pids_np = toks["pids"]                                                     # (44,) int32
    global_np = toks["global"]                                                 # (20,) float32

    planets_t = torch.from_numpy(planets_np).unsqueeze(0).to(device)           # (1, 44, 146) float32
    pmask_t = torch.from_numpy(pmask_np).unsqueeze(0).to(device)               # (1, 44) bool
    pids_t = torch.from_numpy(pids_np).unsqueeze(0).to(device)                 # (1, 44) int32
    global_t = torch.from_numpy(global_np).unsqueeze(0).to(device)             # (1, 20) float32

    by_id = {int(p[P_ID]): p for p in raw_planets}
    owned_idx = [
        slot for slot, pid in enumerate(pids_np)
        if pid >= 0 and int(by_id[int(pid)][P_OWNER]) == player and by_id[int(pid)][P_SHIPS] > 0
    ]

    return {
        "batch": {
            "planets": planets_t,                                              # (1, 44, 146) float32
            "pmask": pmask_t,                                                  # (1, 44) bool
            "pids": pids_t,                                                    # (1, 44) int32
            "global": global_t,                                                # (1, 20) float32
        },
        "pids_np": pids_np,                                                    # (44,) int32
        "pmask_np": pmask_np,                                                  # (44,) bool
        "owned_idx": owned_idx,
        "by_id": by_id,
    }


def plan_to_moves(obs, plan, pids_np, by_id):
    """Convert `[(src_slot, tgt_slot, frac), ...]` into legal Kaggle moves via `TargetSolver`."""
    if not plan:
        return []
    solver = TargetSolver(obs)
    moves = []
    remaining = {pid: int(row[P_SHIPS]) for pid, row in by_id.items()}
    for src_slot, tgt_slot, frac in plan:
        src_id = int(pids_np[src_slot])
        tgt_id = int(pids_np[tgt_slot])
        if src_id < 0 or tgt_id < 0 or src_id == tgt_id:
            continue
        garrison = remaining.get(src_id, 0)
        if garrison <= 0:
            continue
        ships = max(1, min(garrison, int(round(garrison * float(frac)))))
        hit = solver.solve(src_id, tgt_id, ships)
        if hit is not None:
            moves.append([src_id, hit[0], ships])
            remaining[src_id] -= ships
    return moves


# =============================================================================
# 2. Opponent Pool, Replay Index Metadata, & Atomic Rolling Checkpointing
# =============================================================================

def sample_opponents(opponent_pool, n_players, game_num, rng, device, neural_cache):
    """Pick `n_players - 1` opponents for this game and instantiate their callables."""
    need = n_players - 1
    chosen_names = [opponent_pool[game_num % len(opponent_pool)]] if need == 1 else rng.choices(opponent_pool, k=need)

    callables = []
    for spec in chosen_names:
        if spec in NEURAL_SPECS:
            fn = build_agent(
                spec,
                n_players=n_players,
                device=device,
                ckpt_dir=PLANNER_CKPT_DIR,
                graph_ckpt_dir=GRAPH_CKPT_DIR,
                cache=neural_cache,
            )
        else:
            fn = as_callable(spec)
        callables.append(fn)
    return chosen_names, callables


def load_replay_index_rows(replay_root):
    index_file = Path(replay_root) / "index.jsonl"
    if not index_file.exists():
        return []
    with open(index_file, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_life_checkpoint(path, life_state):
    """Atomically overwrite the single rolling checkpoint after every game."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(life_state, tmp_path)
    os.replace(tmp_path, path)


def load_life_checkpoint(path, device):
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location=device, weights_only=False)


# =============================================================================
# 3. Birth / Resume: RTLBrain + Two-Speed Optimizer + Elastic Anchor
# =============================================================================

def _make_optimizer(brain, lr):
    """Two-timescale AdamW with low beta1=0.5 so context shifts don't suffer stale momentum overshoot."""
    # Gentler LR on representation/encoding boundary keeps 256-dim search geometry smooth
    slow_mods = ("compressor", "decoder", "concept_axes", "action_encoder")
    fast_mods = ("world_model", "proposer", "power_critic", "confidence_critic")
    return torch.optim.AdamW(
        [
            {"params": [p for m in slow_mods for p in getattr(brain, m).parameters()], "lr": lr * 0.25},
            {"params": [p for m in fast_mods for p in getattr(brain, m).parameters()], "lr": lr},
        ],
        betas=(0.5, 0.99),
        weight_decay=1e-4,
    )


def init_agent_and_optimizer(args, checkpoint=None):
    """Instantiate `RTLBrain`, `RTLAgent`, two-speed optimizer, and neocortical anchor."""
    if checkpoint is not None:
        brain = RTLBrain.from_checkpoint(args.checkpoint, device=args.device)
        anchor = checkpoint.get("anchor_params")
        if anchor is not None:
            anchor = {k: [t.to(args.device) for t in v] for k, v in anchor.items()}
        else:
            anchor = brain.snapshot_anchor()
    else:
        brain = RTLBrain.from_checkpoint(args.bootstrap, device=args.device)
        anchor = brain.snapshot_anchor()

    agent = RTLAgent(
        brain=brain,
        n_players=args.players,
        n_candidates=args.candidates,
        risk_beta=args.risk_beta,
        hold_penalty=args.hold_penalty,
        select_temp=args.select_temp,
        top_p=float(getattr(args, "top_p", 0.55)),
        deterministic=False,
        lookahead=bool(getattr(args, "lookahead", True)),
        carry_runner_up=bool(getattr(args, "carry_runner_up", True)),
        use_reflex_proposals=bool(getattr(args, "use_reflex_proposals", True)),
        device=args.device,
        seed=args.seed,
    )
    optimizer = _make_optimizer(brain, args.lr)
    sleep_optimizer = _make_optimizer(brain, args.lr * 0.25)

    return {
        "brain": brain,
        "agent": agent,
        "optimizer": optimizer,
        "sleep_optimizer": sleep_optimizer,
        "anchor_params": anchor,
        "games_played": checkpoint["games_played"] if checkpoint else 0,
        "total_turns": checkpoint["total_turns"] if checkpoint else 0,
        "total_updates": checkpoint["total_updates"] if checkpoint else 0,
        "win_history": list(checkpoint["win_history"]) if checkpoint else [],
        "rng": np.random.default_rng(args.seed + (checkpoint["games_played"] if checkpoint else 0)),
    }


def pack_checkpoint_state(ctx):
    """Serialize rolling brain weights, slow anchor, and life statistics."""
    anchor_cpu = {k: [t.detach().cpu() for t in v] for k, v in ctx["anchor_params"].items()}
    return {
        "brain": ctx["brain"].pack_state(),
        "anchor_params": anchor_cpu,
        "games_played": ctx["games_played"],
        "total_turns": ctx["total_turns"],
        "total_updates": ctx["total_updates"],
        "win_history": ctx["win_history"],
    }


def reset_agent_for_new_game(ctx, game_seed):
    """Clear per-game carried intentions & optimizer momentum when starting a fresh match."""
    ctx["agent"].reset(seed=game_seed)
    # Clear fast live momentum between distinct opponents so turn 0 never overshoots
    ctx["optimizer"].state.clear()


# =============================================================================
# 4. Reconsolidating Episodic Memory Bank Initialization & Query
# =============================================================================

def init_memory_index(replay_root, ctx, args):
    """Load or seed the capped GPU `EpisodicMemoryBank` linking 256-dim keys to replay anchors."""
    bank = EpisodicMemoryBank(
        replay_root=replay_root,
        d_dream=ctx["brain"].compressor.d_dream,
        max_memories=args.max_memories,
        horizons=ctx["brain"].world_model.horizons,
        device=args.device,
    )
    mem_path = Path(args.memory_index) if args.memory_index else None
    if mem_path is not None and bank.load(mem_path):
        print(f"[MEMORY] Loaded {len(bank):,} episodic anchors from {mem_path}", flush=True)
    elif int(args.seed_memories) <= 0:
        print("[MEMORY] Tabula rasa start: 0 seeded anchors (learning purely from live games).", flush=True)
    else:
        rows = load_replay_index_rows(replay_root)
        if not rows:
            print(f"[MEMORY] No replays found in {replay_root} — starting empty and growing from live matches.", flush=True)
        else:
            t0 = time.time()
            n = bank.seed_from_replays(
                brain=ctx["brain"],
                index_rows=rows,
                max_anchors=args.seed_memories,
                turns_per_game=10,
                seed=args.seed,
            )
            print(f"[MEMORY] Seeded {n:,} episodic anchors from {len(rows):,} replays in {time.time() - t0:.1f}s", flush=True)
            if mem_path is not None and not args.no_save_replays and n > 0:
                bank.save(mem_path)
    return bank


# =============================================================================
# 5. Unified Cognitive Update Step (Shared by Live Play & NREM Sleep)
# =============================================================================

def _cognitive_gradient_step(
    brain,
    optimizer,
    batch,
    anchor_params,
    anchor_weight=0.05,
    policy_winners_only=True,
    include_corrupted_conf=True,
):
    """Run one joint update across `MemoryCompressor`, `SelfRefWorldModel`, `RTLActionProposer`,
    `PowerCritic`, `ConfidenceCritic`, `DreamDecoder`, and `ConceptAxes`.

    Returns `(loss_float, fresh_z_dream_0 (B, 256))` so the caller can immediately
    reconsolidate recalled memory keys!
    """
    brain.set_plastic_train(True)
    B, H = batch["fut_planets"].shape[:2]
    device = batch["planets"].device

    # 1. Frozen Sensory Cortex (no grad)
    z_l0, z_g0, fut_zl, fut_zg = encode_anchor_batch(brain.sensory, batch)         # (B,44,32), (B,64), ...

    # 2. Plastic Working-Memory Compression (grad on turn t; detached future targets prevent collapse!)
    z_d0, attn0 = brain.compressor(z_l0, z_g0, batch["pmask"])                     # (B, 256), (B, M, 44)
    with torch.no_grad():
        z_true_fut = compress_future(brain.compressor, fut_zl, fut_zg, batch["fut_pmask"])  # (B, H, 256)
        a_true_fut = encode_future_actions(brain.action_encoder, fut_zl, batch)    # (B, H, 64)

    a_0 = brain.action_encoder(z_l0, batch["launched"] > 0.5, batch["target_slot"], batch["launch_frac"])  # (B, 64)
    pred = brain.world_model(z_d0, a_0)
    valid = batch["fut_valid"].bool()                                              # (B, H)
    seq_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), valid], dim=1)  # (B, H+1)

    # 3. World Model + DreamDecoder + 4 Linear Concept Axes
    loss_wm, _ = world_model_loss(pred, z_d0, z_true_fut, a_true_fut, valid)
    loss_dec, _ = dream_grounding_loss(brain.decoder, z_d0, attn0, batch, concept_axes=brain.concept_axes)

    # 4. Sequence PowerCritic (on 50% true + 50% dreamed trajectories with RL territory shaping + collapse guard)
    true_seq = torch.cat([z_d0.detach().unsqueeze(1), z_true_fut], dim=1)          # (B, H+1, 256)
    rl_target = compute_rl_power_target(batch)                                     # (B,) in [-1, 1]
    win_frac = float(batch["win"].float().mean().item())
    # Damp binary win-head update if local neighborhood is severely one-sided so PowerCritic NEVER collapses
    win_bce_w = 0.15 if (win_frac > 0.80 or win_frac < 0.20) else 1.0
    loss_pc_true, _ = power_critic_loss(
        brain.power_critic, true_seq, batch["win"], batch["future_share"],
        valid_mask=seq_mask, rl_target=rl_target, win_bce_weight=win_bce_w,
    )
    loss_pc_dream, _ = power_critic_loss(
        brain.power_critic, pred["z_seq"].detach(), batch["win"], batch["future_share"],
        valid_mask=seq_mask, rl_target=rl_target, win_bce_weight=win_bce_w,
    )
    loss_pc = 0.5 * loss_pc_true + 0.5 * loss_pc_dream

    # 5. Sequence ConfidenceCritic (exact dream-vs-reality error + optional OOD corrupted negatives)
    c_true = confidence_targets(pred["z_hats"], z_true_fut)                        # (B, H)
    if include_corrupted_conf and B >= 4:
        nb = max(1, B // 4)
        z_bad, a_bad, c_bad = make_corrupted_rollouts(pred["z_seq"][:nb], pred["a_seq"][:nb])
        z_cc = torch.cat([pred["z_seq"].detach(), z_bad], dim=0)                   # (B+nb, H+1, 256)
        a_cc = torch.cat([pred["a_seq"].detach(), a_bad], dim=0)                   # (B+nb, H+1, 64)
        c_cc = torch.cat([c_true, c_bad], dim=0)                                   # (B+nb, H)
        v_cc = torch.cat([valid, valid[:nb]], dim=0)                               # (B+nb, H)
    else:
        z_cc, a_cc, c_cc, v_cc = pred["z_seq"].detach(), pred["a_seq"].detach(), c_true, valid
    loss_cc, _ = confidence_critic_loss(brain.confidence_critic, z_cc, a_cc, c_cc, v_cc)

    # 6. Action Proposer (fresh + intent-decoding; winners only so losing blunders aren't imitated)
    if policy_winners_only:
        w_mask = batch["win"] > 0.5                                                # (B,)
    else:
        w_mask = torch.ones(B, dtype=torch.bool, device=device)                    # (B,)
    if w_mask.any():
        wb = {k: v[w_mask] for k, v in batch.items()}
        loss_pol, _ = proposer_loss(
            brain.proposer,
            z_l0[w_mask],
            z_d0[w_mask],
            wb,
            intent_vec=a_0[w_mask].detach(),
            intent_dropout=0.5,
        )
    else:
        loss_pol = z_d0.sum() * 0.0

    # 7. Elastic spring pull toward slow neocortical anchor weights
    loss_anchor = brain.anchor_penalty(anchor_params)
    total = loss_wm + 0.40 * loss_dec + 0.50 * loss_pc + 0.40 * loss_cc + 0.50 * loss_pol + anchor_weight * loss_anchor

    if not torch.isfinite(total):
        brain.set_plastic_train(False)
        return None, z_d0.detach()

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    all_params = [p for m in brain.PLASTIC_NAMES for p in getattr(brain, m).parameters()]
    torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
    optimizer.step()
    brain.set_plastic_train(False)
    return float(total.item()), z_d0.detach()


@torch.no_grad()
def encode_live_state(ctx, live_obs):
    """Run frozen `SensoryEncoder` + plastic `MemoryCompressor` on the current live turn."""
    brain = ctx["brain"]
    brain.set_plastic_train(False)
    z_local, z_global = brain.sensory(live_obs["batch"])                           # (1, 44, 32), (1, 64)
    z_dream, attn = brain.compressor(z_local, z_global, live_obs["batch"]["pmask"])  # (1, 256), (1, M, 44)
    return z_local, z_dream, attn


def realtime_train_step(ctx, bank, z_dream_live, args):
    """Query exact+stochastic memories, run 1 high-LR adaptation step, and reconsolidate keys."""
    indices, batch = bank.query(
        query_z_dream=z_dream_live,
        batch_size=args.batch_size,
        n_exact=args.n_exact,
        n_stochastic=max(0, args.batch_size - args.n_exact - args.n_rehearsal),
        step=ctx["total_turns"],
        rng=ctx["rng"],
    )
    if batch is None:
        return None

    loss_val, fresh_zd = _cognitive_gradient_step(
        brain=ctx["brain"],
        optimizer=ctx["optimizer"],
        batch=batch,
        anchor_params=ctx["anchor_params"],
        anchor_weight=args.anchor_weight,
        policy_winners_only=True,
        include_corrupted_conf=True,
    )
    if loss_val is not None:
        # Reconsolidation-on-recall: overwrite retrieved bank keys with fresh z_dream!
        bank.reconsolidate(indices, fresh_zd, step=ctx["total_turns"])
        ctx["total_updates"] += 1
    return loss_val


def select_live_moves(ctx, obs, live_obs, z_local, z_dream, step=0, attn=None):
    """Select moves using freshly adapted weights + Dual Critics + carried-over intentions + reflex proposals."""
    extra = (
        propose_reflex_plans(obs, live_obs["pids_np"], live_obs["owned_idx"])
        if ctx["agent"].use_reflex_proposals
        else None
    )
    plan = ctx["agent"].choose_plan(
        z_local,
        z_dream,
        live_obs["batch"]["pmask"],
        live_obs["owned_idx"],
        step=step,
        attn=attn,
        extra_candidates=extra,
    )
    return plan_to_moves(obs, plan, live_obs["pids_np"], live_obs["by_id"])


# =============================================================================
# 6. 4-Stage Post-Game Sleep Consolidation ("NREM + REM + Reconsolidate + EMA")
# =============================================================================

def _rem_dream_step(brain, optimizer, recent_batch, anchor_params, anchor_weight=0.05):
    """REM Stage: perturb recent memories along learned `ConceptAxes` + Gaussian noise & counterfactuals.

    Calibrates `ConfidenceCritic` to distinguish true grounded trajectories from concept-shifted /
    perturbed dreams and keeps `PowerCritic` smooth in the recent game's tactical neighborhood.
    """
    brain.set_plastic_train(True)
    B, H = recent_batch["fut_planets"].shape[:2]
    device = recent_batch["planets"].device

    with torch.no_grad():
        z_l0, z_g0, fut_zl, fut_zg = encode_anchor_batch(brain.sensory, recent_batch)
        z_d0, _ = brain.compressor(z_l0, z_g0, recent_batch["pmask"])              # (B, 256)
        z_true_fut = compress_future(brain.compressor, fut_zl, fut_zg, recent_batch["fut_pmask"])
        a_0 = brain.action_encoder(z_l0, recent_batch["launched"] > 0.5, recent_batch["target_slot"], recent_batch["launch_frac"])

        # Real dream from recent game anchor
        pred_real = brain.world_model(z_d0, a_0)
        c_real = confidence_targets(pred_real["z_hats"], z_true_fut)               # (B, H)

        # Directed REM perturbation along learned concept directions (e.g. +imminent_danger, +game_phase)
        dirs = brain.concept_axes.unit_directions()                                # (4, 256)
        chosen_axis = torch.randint(0, dirs.size(0), (B,), device=device)          # (B,)
        eps_scale = (torch.rand(B, 1, device=device) * 1.4 + 0.4) * torch.sign(torch.randn(B, 1, device=device))
        z_rem = z_d0 + eps_scale * dirs[chosen_axis] + 0.35 * torch.randn_like(z_d0)  # (B, 256)
        a_rem = torch.roll(a_0, shifts=1, dims=0) if B > 1 else (a_0 + 0.5 * torch.randn_like(a_0))
        pred_rem = brain.world_model(z_rem, a_rem)
        # Measure how far the REM-perturbed dream diverged from real outcome -> low-to-medium confidence target
        c_rem = confidence_targets(pred_rem["z_hats"], z_true_fut, alpha=1.5) * 0.5  # (B, H)

    valid = recent_batch["fut_valid"].bool()                                       # (B, H)
    z_cc = torch.cat([pred_real["z_seq"], pred_rem["z_seq"]], dim=0)               # (2B, H+1, 256)
    a_cc = torch.cat([pred_real["a_seq"], pred_rem["a_seq"]], dim=0)               # (2B, H+1, 64)
    c_cc = torch.cat([c_real, c_rem], dim=0)                                       # (2B, H)
    v_cc = torch.cat([valid, valid], dim=0)                                        # (2B, H)

    loss_cc, _ = confidence_critic_loss(brain.confidence_critic, z_cc, a_cc, c_cc, v_cc)
    loss_anchor = brain.anchor_penalty(anchor_params)
    loss = loss_cc + anchor_weight * loss_anchor

    if not torch.isfinite(loss):
        brain.set_plastic_train(False)
        return None
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(brain.confidence_critic.parameters(), max_norm=1.0)
    optimizer.step()
    brain.set_plastic_train(False)
    return float(loss.item())


def reflect_on_game(ctx, bank, new_game_bundle, game_file, hero_seat, row, args):
    """4-Stage Post-Game Sleep Consolidation Cycle."""
    brain = ctx["brain"]
    game, fc, targets = new_game_bundle
    T = len(game)
    horizons = brain.world_model.horizons
    rng = ctx["rng"]

    # Always include BOTH hero POV AND a contrasting opponent POV (50/50 win/loss contrast for PowerCritic;
    # RTLActionProposer still filters strictly to `win > 0.5` so losing blunders are never imitated!)
    winner = int(row.get("winner", -1))
    seats = [hero_seat]
    if 0 <= winner < game.n_players and winner != hero_seat:
        seats.append(winner)
    else:
        other_seats = [s for s in range(game.n_players) if s != hero_seat]
        if other_seats:
            seats.append(other_seats[0])

    # Pre-build sample pool from the just-finished game (bias slightly toward mid/late decisive turns)
    new_samples = []
    if T >= 3:
        for seat in seats:
            for t in range(0, T - 1):
                new_samples.append(make_anchor_sample(game, fc, targets, t, seat, horizons=horizons))

    # --- STAGE 1: NREM Episodic Replay (70% new game + 30% episodic bank rehearsal) ---
    nrem_losses = []
    n_new = max(1, int(round(args.batch_size * 0.70)))
    n_old = max(0, args.batch_size - n_new)
    if new_samples and args.reflection_steps > 0:
        for _ in range(args.reflection_steps):
            chosen_new = [new_samples[int(i)] for i in rng.integers(0, len(new_samples), size=min(n_new, len(new_samples)))]
            old_samples = []
            if n_old > 0 and len(bank) > 0:
                old_idxs = rng.integers(0, len(bank), size=min(n_old, len(bank)))
                for oi in old_idxs:
                    gf, t_o, pl_o = bank.pointers[int(oi)]
                    try:
                        og, ofc, ot = bank.get_bundle(gf)
                        old_samples.append(make_anchor_sample(og, ofc, ot, t_o, pl_o, horizons=horizons))
                    except Exception:
                        continue
            batch = collate(chosen_new + old_samples)
            batch = {k: v.to(args.device, non_blocking=True) for k, v in batch.items()}
            lv, _ = _cognitive_gradient_step(
                brain=brain,
                optimizer=ctx["sleep_optimizer"],
                batch=batch,
                anchor_params=ctx["anchor_params"],
                anchor_weight=args.anchor_weight * 0.5,
                policy_winners_only=True,
                include_corrupted_conf=True,
            )
            if lv is not None:
                nrem_losses.append(lv)
                ctx["total_updates"] += 1

        # --- STAGE 2: REM Perturbed Dreaming (Concept-Axis & Counterfactual Calibration) ---
        rem_steps = max(2, args.reflection_steps // 4)
        for _ in range(rem_steps):
            sub = [new_samples[int(i)] for i in rng.integers(0, len(new_samples), size=min(args.batch_size, len(new_samples)))]
            rb = {k: v.to(args.device, non_blocking=True) for k, v in collate(sub).items()}
            _rem_dream_step(brain, ctx["sleep_optimizer"], rb, ctx["anchor_params"], anchor_weight=args.anchor_weight * 0.5)

    # --- STAGE 3: Ingest New Game (Prototype Merge + Prune) + Smart Sleep Reconsolidation Sweep ---
    n_add, n_merge, n_prune, recent_keys = bank.ingest_game(
        brain=brain,
        game_file=game_file,
        game_bundle=new_game_bundle,
        hero_seat=hero_seat,
        row=row,
        step=ctx["total_turns"],
        stride=2,
        merge_thresh=args.merge_thresh,
    )
    n_refreshed = bank.sleep_reconsolidate_sweep(
        brain=brain,
        step=ctx["total_turns"],
        recent_keys=recent_keys,
        n_stale=args.sleep_stale,
        n_adjacent=args.sleep_adjacent,
    )

    # --- STAGE 4: Slow Neocortical Anchor Consolidation (Two-Speed Weights) ---
    brain.consolidate_anchor(ctx["anchor_params"], ema_decay=args.anchor_ema)

    return {
        "nrem_loss": float(np.mean(nrem_losses)) if nrem_losses else None,
        "added": n_add,
        "merged": n_merge,
        "pruned": n_prune,
        "refreshed": n_refreshed,
    }


# =============================================================================
# 7. Single-Game Runner & Continuous "Life" Loop
# =============================================================================

def _build_game_meta(game, recorder, agent_names, seed, start_mode, source):
    config = game.env.configuration
    scores = game.scores()
    best = max(scores)
    return {
        "format_version": FORMAT_VERSION,
        "seed": seed,
        "n_players": game.n_players,
        "agents": list(agent_names),
        "noise": [0.0] * game.n_players,
        "start": start_mode,
        "source": source,
        "n_states": game.step_count + 1,
        "n_base_planets": recorder.n_base_planets,
        "angular_velocity": game.shared.angular_velocity,
        "episode_steps": config.episodeSteps,
        "ship_speed": config.shipSpeed,
        "comet_speed": config.cometSpeed,
        "rewards": game.rewards,
        "final_scores": scores,
        "winner": scores.index(best) if best > 0 and scores.count(best) == 1 else -1,
    }


def play_one_life_game(ctx, bank, opponent_names, opponent_callables, hero_seat, game_seed, args):
    t0 = time.time()
    n_players = args.players
    random.seed(game_seed)
    game = FastGame(n_players=n_players, seed=game_seed)

    start_mode = "standard"
    if args.scrambled_prob > 0.0 and random.Random(f"life-start-{game_seed}").random() < args.scrambled_prob:
        scramble_start(game, random.Random(f"scramble-{game_seed}"))
        start_mode = "scrambled"

    agent_names = []
    seat_opponents = {}
    opp_iter = iter(zip(opponent_names, opponent_callables))
    for seat in range(n_players):
        if seat == hero_seat:
            agent_names.append(args.agent_name)
        else:
            opp_name, opp_fn = next(opp_iter)
            if hasattr(opp_fn, "reset"):
                try:
                    opp_fn.reset(seed=game_seed + seat)
                except TypeError:
                    opp_fn.reset()
            agent_names.append(opp_name)
            seat_opponents[seat] = opp_fn

    reset_agent_for_new_game(ctx, game_seed)
    turns = start_turns(game.planets, n_players)
    recorder = Recorder(game)
    config = game.env.configuration

    losses, confs = [], []
    while True:
        recorder.snapshot()
        if game.done:
            break

        actions = [None] * n_players
        for seat in range(n_players):
            obs = game.observation(seat)
            if seat != hero_seat:
                actions[seat] = seat_opponents[seat](obs, config)
                continue

            live_obs = obs_to_tensors(obs, n_players, turns=turns, device=args.device)
            z_local, z_dream, attn = encode_live_state(ctx, live_obs)              # (1, 44, 32), (1, 256), (1, M, 44)

            if args.train_every > 0 and (game.step_count % args.train_every == 0):
                lv = realtime_train_step(ctx, bank, z_dream, args)
                if lv is not None:
                    losses.append(lv)
                # Re-encode compressed z_dream with freshly adapted weights before choosing action!
                z_local, z_dream, attn = encode_live_state(ctx, live_obs)          # (1, 44, 32), (1, 256), (1, M, 44)

            actions[seat] = select_live_moves(ctx, obs, live_obs, z_local, z_dream, step=game.step_count, attn=attn)
            if "conf" in ctx["agent"].last_diag:
                confs.append(ctx["agent"].last_diag["conf"])
            ctx["total_turns"] += 1

        recorder.record_actions(actions)
        game.step(actions)
        recorder.check()

    meta = _build_game_meta(game, recorder, agent_names, game_seed, start_mode, args.source)
    arrays = recorder.arrays(meta)
    hero_reward = int(meta["rewards"][hero_seat])
    return arrays, meta, {
        "steps": game.step_count,
        "reward": hero_reward,
        "won": hero_reward == 1,
        "hero_score": int(meta["final_scores"][hero_seat]),
        "opp_scores": [int(s) for i, s in enumerate(meta["final_scores"]) if i != hero_seat],
        "avg_loss": float(np.mean(losses)) if losses else None,
        "avg_conf": float(np.mean(confs)) if confs else None,
        "elapsed_s": time.time() - t0,
    }


def run_life_loop(args):
    opponent_pool = [s.strip() for s in args.opponents.split(",") if s.strip()]
    if not opponent_pool:
        raise ValueError("Provide at least one opponent via --opponents.")

    replay_root = Path(args.replays)
    ckpt_path = Path(args.checkpoint)

    # PHASE 1: Birth (from bootstrap) or Resume (from single rolling life checkpoint)
    existing_ckpt = load_life_checkpoint(ckpt_path, device=args.device)
    ctx = init_agent_and_optimizer(args, checkpoint=existing_ckpt)
    bank = init_memory_index(replay_root, ctx, args)

    rng = random.Random(args.seed + ctx["games_played"])
    neural_cache = {}
    save_replays = not args.no_save_replays
    next_idx = next_replay_index(replay_root) if save_replays else None

    status = f"Resumed at game {ctx['games_played']}" if existing_ckpt else f"Born from {args.bootstrap}"
    print(
        f"[LIFE] {status} | device={args.device} | lr={args.lr:g} | train_every={args.train_every} | "
        f"opponents={opponent_pool} | bank={len(bank):,}/{args.max_memories:,} | save_replays={save_replays}",
        flush=True,
    )

    session_wins = 0
    for local_i in range(1, args.games + 1):
        life_game_num = ctx["games_played"] + 1
        game_seed = args.seed + life_game_num * 1009
        hero_seat = (life_game_num - 1) % args.players

        opp_names, opp_callables = sample_opponents(
            opponent_pool, args.players, life_game_num - 1, rng, args.device, neural_cache
        )

        arrays, meta, info = play_one_life_game(
            ctx, bank, opp_names, opp_callables, hero_seat, game_seed, args
        )

        # Commit finished game to replay_memory/ (or temp bundle in dry-run)
        if save_replays:
            row = append_replay(replay_root, arrays, index=next_idx, precompute_now=True)
            next_idx += 1
            game_file = row["file"]
            new_bundle = _load_game_bundle(replay_root, game_file, include_targets=True)
        else:
            from functions.precompute import forecast_game, resolve_game_targets

            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_npz = Path(tmp_dir) / "dryrun_game.npz"
                save_replay(tmp_npz, arrays)
                mem_game = Replay(tmp_npz)
            new_bundle = (mem_game, forecast_game(mem_game), resolve_game_targets(mem_game))
            game_file = None
            row = {
                "index": -1,
                "file": None,
                "agents": meta["agents"],
                "rewards": meta["rewards"],
                "winner": meta["winner"],
                "n_states": meta["n_states"],
                "source": args.source,
            }

        # 4-Stage Sleep Consolidation (NREM + REM + Reconsolidate/Merge/Prune + Anchor EMA)
        sleep = reflect_on_game(ctx, bank, new_bundle, game_file, hero_seat, row, args)

        # Overwrite the SINGLE rolling checkpoint (and persist memory index if saving)
        ctx["games_played"] = life_game_num
        ctx["win_history"].append(1 if info["won"] else 0)
        if info["won"]:
            session_wins += 1
        save_life_checkpoint(ckpt_path, pack_checkpoint_state(ctx))
        if save_replays and args.memory_index:
            bank.save(args.memory_index)

        recent_wr = 100.0 * sum(ctx["win_history"][-20:]) / len(ctx["win_history"][-20:])
        outcome = "WIN " if info["won"] else ("TIE " if info["reward"] == 0 else "LOSS")
        l_str = f"live={info['avg_loss']:.3f}" if info["avg_loss"] is not None else "live=-"
        r_str = f"nrem={sleep['nrem_loss']:.3f}" if sleep["nrem_loss"] is not None else "nrem=-"
        c_str = f"conf={info['avg_conf']:.2f}" if info["avg_conf"] is not None else "conf=-"
        print(
            f"  [game {life_game_num:4d} ({local_i}/{args.games})] seat={hero_seat} vs {opp_names} -> "
            f"{outcome} ({info['hero_score']} vs {info['opp_scores']}, {info['steps']}t, {info['elapsed_s']:.1f}s) | "
            f"{l_str} {r_str} {c_str} | mem +{sleep['added']}/m{sleep['merged']}/r{sleep['refreshed']} (N={len(bank):,}) | "
            f"last20={recent_wr:5.1f}%",
            flush=True,
        )

    print(
        f"[LIFE] Session done: {session_wins}/{args.games} wins ({100.0 * session_wins / args.games:.1f}%). "
        f"Rolling checkpoint overwritten at {ckpt_path}",
        flush=True,
    )


# =============================================================================
# 8. Test-Time Live-Adapting Wrapper for Benchmarking (`--mode rtl_live`)
# =============================================================================

class LiveAdaptingRTLAgent:
    """Kaggle-callable wrapper that runs real-time episodic-memory adaptation DURING matches.

    Supports both evaluation protocols cleanly without ever mutating checkpoints on disk:
      - `reset_each_game=True` (default): restores plastic weights, optimizer, and memory keys
        to the loaded checkpoint at the start of every match so each opponent gets a fair test.
      - `reset_each_game=False` (`--rtl-live-persist`): lets live in-match weight & memory
        adaptations carry over continuously from match to match!
    """

    def __init__(
        self,
        ckpt_path=DEFAULT_LIFE_CKPT,
        memory_index_path=DEFAULT_MEMORY_INDEX,
        replay_root=DEFAULT_REPLAYS,
        n_players=2,
        n_candidates=20,
        train_every=2,
        lr=3e-4,
        anchor_weight=0.15,
        batch_size=32,
        n_exact=8,
        n_rehearsal=8,
        reset_each_game=True,
        deterministic=True,
        device="cuda",
        seed=0,
    ):
        from types import SimpleNamespace

        self.ckpt_path = Path(ckpt_path)
        self.memory_index_path = Path(memory_index_path) if memory_index_path else None
        self.replay_root = Path(replay_root)
        self.n_players = int(n_players)
        self.train_every = int(train_every)
        self.reset_each_game = bool(reset_each_game)
        self.device = device
        self.turns = None

        self.brain = RTLBrain.from_checkpoint(self.ckpt_path, device=device)
        # Preserve clean snapshots for fast per-game resets (CPU RAM so zero extra VRAM!)
        self._init_plastic = {
            name: {k: v.detach().cpu().clone() for k, v in getattr(self.brain, name).state_dict().items()}
            for name in self.brain.PLASTIC_NAMES
        }
        ckpt_raw = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        raw_anchor = ckpt_raw.get("anchor_params")
        if raw_anchor is not None:
            self.anchor_params = {k: [t.to(device) for t in v] for k, v in raw_anchor.items()}
        else:
            self.anchor_params = self.brain.snapshot_anchor()

        self.agent = RTLAgent(
            brain=self.brain,
            n_players=self.n_players,
            n_candidates=int(n_candidates),
            deterministic=bool(deterministic),
            lookahead=True,
            carry_runner_up=True,
            device=device,
            seed=seed,
        )
        self.lr = float(lr)
        self.optimizer = _make_optimizer(self.brain, self.lr)
        self._args = SimpleNamespace(
            batch_size=int(batch_size),
            n_exact=int(n_exact),
            n_rehearsal=int(n_rehearsal),
            anchor_weight=float(anchor_weight),
        )
        self.ctx = {
            "brain": self.brain,
            "agent": self.agent,
            "optimizer": self.optimizer,
            "anchor_params": self.anchor_params,
            "total_turns": 0,
            "total_updates": 0,
            "rng": np.random.default_rng(seed),
        }

        self.bank = EpisodicMemoryBank(self.replay_root, max_memories=50_000, device=device)
        loaded = self.memory_index_path is not None and self.bank.load(self.memory_index_path)
        if not loaded:
            rows = load_replay_index_rows(self.replay_root)
            self.bank.seed_from_replays(self.brain, rows, max_anchors=8_000, turns_per_game=8, seed=seed)
        self._init_keys = self.bank.keys.detach().cpu().clone() if self.reset_each_game else None

    def reset(self, seed=None):
        self.turns = None
        if seed is not None:
            self.ctx["rng"] = np.random.default_rng(seed)
        if self.reset_each_game:
            for name, sd in self._init_plastic.items():
                getattr(self.brain, name).load_state_dict({k: v.to(self.device) for k, v in sd.items()})
            self.optimizer = _make_optimizer(self.brain, self.lr)
            self.ctx["optimizer"] = self.optimizer
            if self._init_keys is not None:
                self.bank.keys.copy_(self._init_keys.to(self.device))
        self.agent.reset(seed=seed)

    def __call__(self, obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else obs.step)
        planets = obs["planets"] if isinstance(obs, dict) else obs.planets
        if step == 0 or self.turns is None:
            self.turns = start_turns(planets, self.n_players)

        live_obs = obs_to_tensors(obs, self.n_players, self.turns, self.device)
        z_local, z_dream, attn = encode_live_state(self.ctx, live_obs)

        if self.train_every > 0 and step > 0 and (step % self.train_every == 0) and len(self.bank) > 0:
            realtime_train_step(self.ctx, self.bank, z_dream, self._args)
            z_local, z_dream, attn = encode_live_state(self.ctx, live_obs)

        moves = select_live_moves(self.ctx, obs, live_obs, z_local, z_dream, step=step, attn=attn)
        self.ctx["total_turns"] += 1
        return moves


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=10, help="consecutive games to live in this run")
    ap.add_argument("--players", type=int, choices=(2, 4), default=2, help="players per game (2 or 4)")
    ap.add_argument("--opponents", default=DEFAULT_OPPONENTS, help="comma-separated opponent pool")
    ap.add_argument("--agent-name", default="rtl_agent", help="label saved in index.jsonl['agents']")
    ap.add_argument("--source", default="rtl_life", help="label saved in index.jsonl['source']")
    ap.add_argument("--replays", default=str(DEFAULT_REPLAYS), help="replay_memory/ root")
    ap.add_argument("--bootstrap", default=str(DEFAULT_BOOTSTRAP_CKPT), help="initial pretrained bootstrap checkpoint")
    ap.add_argument("--checkpoint", default=str(DEFAULT_LIFE_CKPT), help="single rolling life checkpoint (overwritten)")
    ap.add_argument("--memory-index", default=str(DEFAULT_MEMORY_INDEX), help="cached episodic memory bank path")
    ap.add_argument("--no-save-replays", action="store_true", help="dry-run without writing to replay_memory/")
    ap.add_argument("--scrambled-prob", type=float, default=0.0, help="fraction of scrambled mid-game starts")
    ap.add_argument("--candidates", type=int, default=20, help="K candidate plans evaluated per turn")
    ap.add_argument("--risk-beta", type=float, default=0.10, help="log-confidence risk penalty weight (beta * ln(conf))")
    ap.add_argument("--hold-penalty", type=float, default=0.0, help="optional tie-breaker against late-game HOLD")
    ap.add_argument("--select-temp", type=float, default=0.003, help="softmax action-selection temperature (calibrated to ~0.01 utility spread)")
    ap.add_argument("--batch-size", type=int, default=32, help="real-time memory batch size B")
    ap.add_argument("--n-exact", type=int, default=8, help="guaranteed exact global top-K matches per query")
    ap.add_argument("--n-rehearsal", type=int, default=8, help="random global rehearsal anchors per query")
    ap.add_argument("--train-every", type=int, default=2, help="live update every N turns (0 disables live updates)")
    ap.add_argument("--reflection-steps", type=int, default=16, help="NREM post-game reflection updates")
    ap.add_argument("--max-memories", type=int, default=50_000, help="hard cap on stored episodic anchors")
    ap.add_argument("--seed-memories", type=int, default=12_000, help="initial anchors seeded on first birth")
    ap.add_argument("--merge-thresh", type=float, default=0.985, help="cosine threshold for prototype merging")
    ap.add_argument("--sleep-stale", type=int, default=128, help="high-value stale anchors reconsolidated per sleep")
    ap.add_argument("--sleep-adjacent", type=int, default=128, help="recent-neighborhood anchors reconsolidated per sleep")
    ap.add_argument("--lr", type=float, default=3e-4, help="fast real-time adaptation LR (balanced against critic stability)")
    ap.add_argument("--anchor-weight", type=float, default=0.15, help="soft elastic spring pull toward slow anchor")
    ap.add_argument("--anchor-ema", type=float, default=0.97, help="post-sleep slow neocortical anchor EMA decay")
    ap.add_argument("--seed", type=int, default=900000, help="base map seed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


if __name__ == "__main__":
    run_life_loop(parse_args())
