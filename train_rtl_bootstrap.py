"""Offline 3-Stage Bootstrap Training for the RTL Brain on top of frozen `SensoryEncoder`.

Trains all plastic cognitive modules together before the agent begins its live
`realtime.py` "life", saving one unified checkpoint `checkpoints/rtl_bootstrap.pt`:

  Stage 1 — Joint Working Memory + Self-Referential World Model (`AnchorHorizonDataset`):
    Co-trains `MemoryCompressor` + `DreamDecoder` + `ConceptAxes` + `ActionEncoder`
    + `SelfRefWorldModel` + warm-up `PowerCritic` & `RTLActionProposer` using an EMA
    target compressor/action-encoder to prevent representation collapse.

  Stage 2 — Strong-Bot Motor Cortex Sharpening (`ForecastDataset`, winners + strong agents):
    Sharpens `RTLActionProposer` (with `intent_dropout=0.5`) on winning strong-bot
    and Kaggle top-10% trajectories so both fresh proposals and `a_hat_1` continuation
    decoding are crisp.

  Stage 3 — Sequence Dual Critics (`PowerCritic` + `ConfidenceCritic`) + WM Value Polish:
    Trains `PowerCritic` on a 50/50 mix of real + dreamed trajectories, trains
    `ConfidenceCritic` on exact anchor dream-vs-reality errors + corrupted OOD rollouts,
    and polishes `SelfRefWorldModel` with frozen `PowerCritic` alignment.

Usage:
    .venv\\Scripts\\python train_rtl_bootstrap.py
    .venv\\Scripts\\python train_rtl_bootstrap.py --stage1-steps 4000 --stage2-steps 2500 --stage3-steps 2500
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.dataset import ForecastDataset, collate
from functions.nn_utils import to_device
from LSTM_World_Model import (
    D_ACTION,
    RTL_HORIZONS,
    ActionEncoder,
    AnchorHorizonDataset,
    SelfRefWorldModel,
    world_model_loss,
)
from policy import STRONG_AGENTS
from rtl_encoder import (
    ATTN_TEMP,
    D_DREAM,
    D_SLOT,
    N_QUERIES,
    ConceptAxes,
    DreamDecoder,
    MemoryCompressor,
    dream_grounding_loss,
    load_sensory_encoder,
)
from rtl_modules import (
    ConfidenceCritic,
    PowerCritic,
    RTLActionProposer,
    compute_rl_power_target,
    confidence_critic_loss,
    confidence_targets,
    make_corrupted_rollouts,
    power_critic_loss,
    proposer_loss,
)

REPLAYS = ROOT / "replay_memory"
DEFAULT_SENSORY = ROOT / "checkpoints" / "rtl_sensory.pt"
DEFAULT_OUT = ROOT / "checkpoints" / "rtl_bootstrap.pt"


@torch.no_grad()
def _ema_update(target, online, decay=0.99):
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.data.mul_(decay).add_(po.data, alpha=1.0 - decay)


@torch.no_grad()
def encode_anchor_batch(sensory, batch):
    """Run frozen `SensoryEncoder` over turn `t` and all `H` future horizons in one pass."""
    B, H = batch["fut_planets"].shape[:2]
    z_l0, z_g0 = sensory(batch)                                                    # (B, 44, dl), (B, dg)

    fut_flat = {
        "planets": batch["fut_planets"].reshape(B * H, 44, -1),                    # (B*H, 44, 146)
        "pmask": batch["fut_pmask"].reshape(B * H, 44),                            # (B*H, 44)
        "global": batch["fut_global"].reshape(B * H, -1),                          # (B*H, 20)
    }
    fut_zl, fut_zg = sensory(fut_flat)                                             # (B*H, 44, dl), (B*H, dg)
    return (
        z_l0,                                                                      # (B, 44, dl)
        z_g0,                                                                      # (B, dg)
        fut_zl.view(B, H, 44, -1),                                                 # (B, H, 44, dl)
        fut_zg.view(B, H, -1),                                                     # (B, H, dg)
    )


def compress_future(compressor, fut_zl, fut_zg, fut_pmask):
    """Compress `(B, H, 44, dl)` + `(B, H, dg)` -> `(B, H, d_dream)`."""
    B, H = fut_zl.shape[:2]
    z_d, _ = compressor(
        fut_zl.reshape(B * H, 44, -1),
        fut_zg.reshape(B * H, -1),
        fut_pmask.reshape(B * H, 44),
    )
    return z_d.view(B, H, -1)                                                      # (B, H, d_dream)


def encode_future_actions(action_encoder, fut_zl, batch):
    """Encode `(B, H)` future replay actions -> `(B, H, d_act)`."""
    B, H = fut_zl.shape[:2]
    a_flat = action_encoder(
        fut_zl.reshape(B * H, 44, -1),
        (batch["fut_launched"] > 0.5).reshape(B * H, 44),
        batch["fut_target_slot"].reshape(B * H, 44),
        batch["fut_launch_frac"].reshape(B * H, 44),
    )
    return a_flat.view(B, H, -1)                                                   # (B, H, d_act)


@torch.no_grad()
def eval_world_and_critics(sensory, modules, val_batches, device):
    """Evaluate dream MSE, action sensitivity (true vs HOLD vs shuffled), PowerCritic acc, Confidence MAE."""
    for m in modules.values():
        m.eval()

    comp = modules["compressor"]
    act_enc = modules["action_encoder"]
    wm = modules["world_model"]
    pc = modules["power_critic"]
    cc = modules["confidence_critic"]
    axes = modules["concept_axes"]

    sums = {}
    for batch in val_batches:
        batch = to_device(batch, device)
        B, H = batch["fut_planets"].shape[:2]
        z_l0, z_g0, fut_zl, fut_zg = encode_anchor_batch(sensory, batch)
        z_d0, attn0 = comp(z_l0, z_g0, batch["pmask"])
        z_true = compress_future(comp, fut_zl, fut_zg, batch["fut_pmask"])
        a_0 = act_enc(z_l0, batch["launched"] > 0.5, batch["target_slot"], batch["launch_frac"])
        a_true = encode_future_actions(act_enc, fut_zl, batch)
        valid = batch["fut_valid"].bool()

        pred = wm(z_d0, a_0)
        _, wm_m = world_model_loss(pred, z_d0, z_true, a_true, valid)

        # Counterfactual action sensitivity on rows that actually launched
        launched_row = ((batch["launched"] > 0.5) & (batch["target_slot"] >= 0)).any(dim=1)
        if launched_row.any() and B > 1:
            a_hold = act_enc(z_l0, torch.zeros_like(batch["owned_mask"]), batch["target_slot"], batch["launch_frac"])
            pred_hold = wm(z_d0, a_hold)
            pred_wrong = wm(z_d0, torch.roll(a_0, shifts=1, dims=0))
            h1_true = (pred["z_hats"][launched_row, 0] - z_true[launched_row, 0]).pow(2).mean().item()
            h1_hold = (pred_hold["z_hats"][launched_row, 0] - z_true[launched_row, 0]).pow(2).mean().item()
            h1_wrong = (pred_wrong["z_hats"][launched_row, 0] - z_true[launched_row, 0]).pow(2).mean().item()
        else:
            h1_true = h1_hold = h1_wrong = wm_m["h1_mse"]

        seq_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), valid], dim=1)
        _, pc_m = power_critic_loss(pc, pred["z_seq"], batch["win"], batch["future_share"], valid_mask=seq_mask)

        c_true = confidence_targets(pred["z_hats"], z_true)
        _, cc_real = confidence_critic_loss(cc, pred["z_seq"], pred["a_seq"], c_true, valid)
        z_bad, a_bad, _ = make_corrupted_rollouts(pred["z_seq"], pred["a_seq"])
        cf_bad = cc(z_bad, a_bad, valid_mask=seq_mask)["conf"].mean().item()

        _, dec_m = dream_grounding_loss(modules["decoder"], z_d0, attn0, batch, concept_axes=axes)

        row_m = {
            "wm_mse": wm_m["wm_mse"],
            "wm_act": wm_m["wm_act"],
            "h1_true": h1_true,
            "h1_hold": h1_hold,
            "h1_wrong": h1_wrong,
            "pc_acc": pc_m["c_acc"],
            "cf_mae": cc_real["cf_mae"],
            "cf_real": cc_real["cf_mean"],
            "cf_bad": cf_bad,
            "d_con": dec_m["d_con"],
        }
        for k, v in row_m.items():
            sums[k] = sums.get(k, 0.0) + v

    for m in modules.values():
        m.train()
    n = len(val_batches)
    return {k: v / n for k, v in sums.items()}


def save_bootstrap(path, sensory_path, sensory_cfg, modules, step_info):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sensory_path": str(sensory_path),
        "sensory_config": sensory_cfg,
        "step_info": step_info,
    }
    for name, mod in modules.items():
        payload[f"{name}_config"] = mod.config
        payload[name] = mod.state_dict()
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    print(f"Saved unified RTL bootstrap checkpoint -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replays", default=str(REPLAYS))
    ap.add_argument("--sensory", default=str(DEFAULT_SENSORY))
    ap.add_argument("--resume", default="", help="optional existing rtl_bootstrap.pt checkpoint to resume/polish")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n-queries", type=int, default=N_QUERIES)
    ap.add_argument("--d-slot", type=int, default=D_SLOT)
    ap.add_argument("--d-dream", type=int, default=D_DREAM)
    ap.add_argument("--stage1-steps", type=int, default=4000, help="joint compressor + WM + decoder + warmup steps")
    ap.add_argument("--stage2-steps", type=int, default=2500, help="strong-bot proposer sharpening steps")
    ap.add_argument("--stage3-steps", type=int, default=2500, help="dual critics + WM value polish steps")
    ap.add_argument("--intent-dropout", type=float, default=0.5, help="Stage-2 intent dropout (higher -> more fresh proposal focus)")
    ap.add_argument("--batch-size", type=int, default=96, help="anchor trajectory batch size (stages 1 & 3)")
    ap.add_argument("--policy-batch", type=int, default=256, help="single-state batch size (stage 2)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = args.device
    sensory = load_sensory_encoder(args.sensory, device=device)
    for p in sensory.parameters():
        p.requires_grad_(False)
    sensory.eval()

    dl, dg = sensory.d_local, sensory.d_global
    modules = {
        "compressor": MemoryCompressor(dl, dg, n_queries=args.n_queries, d_slot=args.d_slot, d_dream=args.d_dream, attn_temp=ATTN_TEMP).to(device),
        "decoder": DreamDecoder(args.d_dream, dg, n_queries=args.n_queries).to(device),
        "concept_axes": ConceptAxes(args.d_dream, dg).to(device),
        "action_encoder": ActionEncoder(dl, D_ACTION).to(device),
        "world_model": SelfRefWorldModel(args.d_dream, dg, D_ACTION, horizons=RTL_HORIZONS).to(device),
        "proposer": RTLActionProposer(dl, args.d_dream, D_ACTION).to(device),
        "power_critic": PowerCritic(args.d_dream).to(device),
        "confidence_critic": ConfidenceCritic(args.d_dream, D_ACTION).to(device),
    }

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        blob = ckpt["brain"] if "brain" in ckpt else ckpt
        for name, mod in modules.items():
            if name in blob:
                mod.load_state_dict(blob[name])
        print(f"Resumed plastic RTL modules from {args.resume}", flush=True)

    total_params = sum(sum(p.numel() for p in m.parameters()) for m in modules.values())
    print(f"RTL Cognitive Stack ({total_params:,} plastic params, frozen sensory dl={dl} dg={dg}) on {device}", flush=True)
    for name, mod in modules.items():
        print(f"  {name:18s}: {sum(p.numel() for p in mod.parameters()):>9,} params", flush=True)

    # Validation anchor batches (only needed if Stage 1 or Stage 3 runs)
    val_anchor_batches = []
    if args.stage1_steps > 0 or args.stage3_steps > 0:
        print("Drawing validation anchor batches...", flush=True)
        val_anchor_ds = AnchorHorizonDataset(args.replays, "validation", horizons=RTL_HORIZONS, pool_size=24, seed=1)
        val_anchor_it = iter(DataLoader(val_anchor_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=0))
        val_anchor_batches = [next(val_anchor_it) for _ in range(8)]

    # -------------------------------------------------------------------------
    # STAGE 1: Joint Working Memory + Self-Referential World Model + Warmup
    # -------------------------------------------------------------------------
    if args.stage1_steps > 0:
        print(f"\n=== STAGE 1: Joint Compressor + WorldModel + Decoder ({args.stage1_steps} steps) ===", flush=True)
        target_comp = copy.deepcopy(modules["compressor"]).eval()
        target_act = copy.deepcopy(modules["action_encoder"]).eval()
        for m in (target_comp, target_act):
            for p in m.parameters():
                p.requires_grad_(False)

        s1_mods = ["compressor", "decoder", "concept_axes", "action_encoder", "world_model", "proposer", "power_critic"]
        s1_params = [p for k in s1_mods for p in modules[k].parameters()]
        opt1 = torch.optim.AdamW(s1_params, lr=args.lr, weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_steps, eta_min=args.lr * 0.1)

        train_ds1 = AnchorHorizonDataset(args.replays, "train", horizons=RTL_HORIZONS, pool_size=24, seed=0)
        loader1 = iter(DataLoader(train_ds1, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers, pin_memory=device == "cuda"))

        started = time.time()
        for step in range(1, args.stage1_steps + 1):
            batch = to_device(next(loader1), device)
            B, H = batch["fut_planets"].shape[:2]
            z_l0, z_g0, fut_zl, fut_zg = encode_anchor_batch(sensory, batch)

            z_d0, attn0 = modules["compressor"](z_l0, z_g0, batch["pmask"])        # (B, 256), (B, M, 44)
            with torch.no_grad():
                z_true_fut = compress_future(target_comp, fut_zl, fut_zg, batch["fut_pmask"])  # (B, H, 256)
                a_true_fut = encode_future_actions(target_act, fut_zl, batch)      # (B, H, 64)

            a_0 = modules["action_encoder"](
                z_l0, batch["launched"] > 0.5, batch["target_slot"], batch["launch_frac"]
            )                                                                      # (B, 64)
            pred = modules["world_model"](z_d0, a_0)
            valid = batch["fut_valid"].bool()                                      # (B, H)
            seq_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), valid], dim=1)

            loss_wm, wm_m = world_model_loss(pred, z_d0, z_true_fut, a_true_fut, valid)
            loss_dec, dec_m = dream_grounding_loss(modules["decoder"], z_d0, attn0, batch, concept_axes=modules["concept_axes"])
            true_seq = torch.cat([z_d0.unsqueeze(1), z_true_fut], dim=1)           # (B, H+1, 256)
            rl_target = compute_rl_power_target(batch)
            loss_pc, pc_m = power_critic_loss(modules["power_critic"], true_seq, batch["win"], batch["future_share"], valid_mask=seq_mask, rl_target=rl_target)

            # Policy warmup only on winning rows
            win_rows = batch["win"] > 0.5
            if win_rows.any():
                win_batch = {k: v[win_rows] for k, v in batch.items()}
                loss_pol, pol_m = proposer_loss(
                    modules["proposer"],
                    z_l0[win_rows],
                    z_d0[win_rows],
                    win_batch,
                    intent_vec=a_0[win_rows].detach(),
                    intent_dropout=0.5,
                )
            else:
                loss_pol = z_d0.sum() * 0.0
                pol_m = {"ptr_acc": 0.0}

            loss = loss_wm + 0.50 * loss_dec + 0.40 * loss_pc + 0.40 * loss_pol
            opt1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
            opt1.step()
            sched1.step()
            _ema_update(target_comp, modules["compressor"], decay=0.99)
            _ema_update(target_act, modules["action_encoder"], decay=0.99)

            if step % 250 == 0:
                rate = 250 * args.batch_size / max(time.time() - started, 1e-6)
                print(
                    f"  [S1 {step:4d}/{args.stage1_steps}] total={loss.item():.3f}  "
                    f"wm={wm_m['wm_mse']:.3f} act={wm_m['wm_act']:.3f} dec={loss_dec.item():.3f} "
                    f"con={dec_m['d_con']:.3f} pc_acc={pc_m['c_acc']:.2f} ptr={pol_m['ptr_acc']:.2f}  ({rate:.0f} samp/s)",
                    flush=True,
                )
                started = time.time()
            if step % 1000 == 0 or step == args.stage1_steps:
                v = eval_world_and_critics(sensory, modules, val_anchor_batches, device)
                print(
                    f"  [S1 VAL {step:4d}] wm={v['wm_mse']:.3f} act={v['wm_act']:.3f} | "
                    f"h1 true={v['h1_true']:.3f} hold={v['h1_hold']:.3f} wrong={v['h1_wrong']:.3f} | "
                    f"pc_acc={v['pc_acc']:.3f} con={v['d_con']:.4f}",
                    flush=True,
                )

    # -------------------------------------------------------------------------
    # STAGE 2: Sharpen RTLActionProposer on Strong Winning Trajectories
    # -------------------------------------------------------------------------
    if args.stage2_steps > 0:
        print(f"\n=== STAGE 2: Strong-Bot Proposer Sharpening ({args.stage2_steps} steps) ===", flush=True)
        modules["compressor"].eval()
        modules["action_encoder"].eval()
        opt2 = torch.optim.AdamW(modules["proposer"].parameters(), lr=args.lr, weight_decay=1e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_steps, eta_min=args.lr * 0.05)

        ds_kw = dict(include_targets=True, winners_only=True, allowed_agents=STRONG_AGENTS, max_noise=0.05)
        val_p_ds = ForecastDataset(args.replays, "validation", seed=2, **ds_kw)
        val_p_it = iter(DataLoader(val_p_ds, batch_size=args.policy_batch, collate_fn=collate, num_workers=0))
        val_p_batches = [next(val_p_it) for _ in range(8)]

        train_p_ds = ForecastDataset(args.replays, "train", seed=3, **ds_kw)
        loader2 = iter(DataLoader(train_p_ds, batch_size=args.policy_batch, collate_fn=collate, num_workers=args.workers, pin_memory=device == "cuda"))

        started = time.time()
        for step in range(1, args.stage2_steps + 1):
            batch = to_device(next(loader2), device)
            with torch.no_grad():
                z_l, z_g = sensory(batch)
                z_d, _ = modules["compressor"](z_l, z_g, batch["pmask"])
                a_true = modules["action_encoder"](z_l, batch["launched"] > 0.5, batch["target_slot"], batch["launch_frac"])

            loss, m = proposer_loss(modules["proposer"], z_l, z_d, batch, intent_vec=a_true, intent_dropout=args.intent_dropout)
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modules["proposer"].parameters(), 1.0)
            opt2.step()
            sched2.step()

            if step % 500 == 0 or step == args.stage2_steps:
                rate = 500 * args.policy_batch / max(time.time() - started, 1e-6)
                # Evaluate both fresh proposal (intent=None) and intent decoding (intent=a_true)
                modules["proposer"].eval()
                fresh_ptr = intent_ptr = fresh_gate = 0.0
                with torch.no_grad():
                    for vb in val_p_batches:
                        vb = to_device(vb, device)
                        zl_v, zg_v = sensory(vb)
                        zd_v, _ = modules["compressor"](zl_v, zg_v, vb["pmask"])
                        at_v = modules["action_encoder"](zl_v, vb["launched"] > 0.5, vb["target_slot"], vb["launch_frac"])
                        _, mf = proposer_loss(modules["proposer"], zl_v, zd_v, vb, intent_vec=None)
                        _, mi = proposer_loss(modules["proposer"], zl_v, zd_v, vb, intent_vec=at_v, intent_dropout=0.0)
                        fresh_ptr += mf["ptr_acc"]
                        intent_ptr += mi["ptr_acc"]
                        fresh_gate += mf["p_gate"]
                modules["proposer"].train()
                nv = len(val_p_batches)
                print(
                    f"  [S2 {step:4d}/{args.stage2_steps}] train={loss.item():.3f} | "
                    f"VAL fresh_gate={fresh_gate/nv:.3f} fresh_ptr={fresh_ptr/nv:.3f} intent_ptr={intent_ptr/nv:.3f}  ({rate:.0f} samp/s)",
                    flush=True,
                )
                started = time.time()

    # -------------------------------------------------------------------------
    # STAGE 3: Sequence Dual Critics (Power + Confidence) + WM Value Polish
    # -------------------------------------------------------------------------
    if args.stage3_steps > 0:
        print(f"\n=== STAGE 3: Dual Sequence Critics + WM Polish ({args.stage3_steps} steps) ===", flush=True)
        modules["compressor"].eval()
        modules["action_encoder"].eval()
        opt_pc = torch.optim.AdamW(modules["power_critic"].parameters(), lr=args.lr, weight_decay=1e-4)
        opt_cc = torch.optim.AdamW(modules["confidence_critic"].parameters(), lr=args.lr, weight_decay=1e-4)
        opt_wm = torch.optim.AdamW(modules["world_model"].parameters(), lr=args.lr * 0.3, weight_decay=1e-4)
        sched_pc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pc, T_max=args.stage3_steps, eta_min=args.lr * 0.05)
        sched_cc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cc, T_max=args.stage3_steps, eta_min=args.lr * 0.05)
        sched_wm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wm, T_max=args.stage3_steps, eta_min=args.lr * 0.05)

        train_ds3 = AnchorHorizonDataset(args.replays, "train", horizons=RTL_HORIZONS, pool_size=24, seed=7)
        loader3 = iter(DataLoader(train_ds3, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers, pin_memory=device == "cuda"))

        started = time.time()
        polish_start = args.stage3_steps // 2
        for step in range(1, args.stage3_steps + 1):
            batch = to_device(next(loader3), device)
            B, H = batch["fut_planets"].shape[:2]
            with torch.no_grad():
                z_l0, z_g0, fut_zl, fut_zg = encode_anchor_batch(sensory, batch)
                z_d0, _ = modules["compressor"](z_l0, z_g0, batch["pmask"])
                z_true_fut = compress_future(modules["compressor"], fut_zl, fut_zg, batch["fut_pmask"])
                a_0 = modules["action_encoder"](z_l0, batch["launched"] > 0.5, batch["target_slot"], batch["launch_frac"])
                a_true_fut = encode_future_actions(modules["action_encoder"], fut_zl, batch)

            valid = batch["fut_valid"].bool()
            seq_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), valid], dim=1)
            true_seq = torch.cat([z_d0.unsqueeze(1), z_true_fut], dim=1)           # (B, H+1, 256)

            # 1. Dream forward (and polish WM in the second half with PowerCritic alignment)
            if step > polish_start:
                pred = modules["world_model"](z_d0, a_0)
                modules["power_critic"].eval()
                loss_wm, _ = world_model_loss(pred, z_d0, z_true_fut, a_true_fut, valid, power_critic=modules["power_critic"])
                modules["power_critic"].train()
                opt_wm.zero_grad(set_to_none=True)
                loss_wm.backward()
                torch.nn.utils.clip_grad_norm_(modules["world_model"].parameters(), 1.0)
                opt_wm.step()
                sched_wm.step()
                z_seq_det = pred["z_seq"].detach()
                a_seq_det = pred["a_seq"].detach()
                z_hats_det = pred["z_hats"].detach()
            else:
                with torch.no_grad():
                    pred = modules["world_model"](z_d0, a_0)
                z_seq_det, a_seq_det, z_hats_det = pred["z_seq"], pred["a_seq"], pred["z_hats"]

            # 2. PowerCritic: 50% real anchor trajectories + 50% dreamed trajectories (RL territory-shaped target!)
            rl_target = compute_rl_power_target(batch)
            loss_pc_real, _ = power_critic_loss(modules["power_critic"], true_seq, batch["win"], batch["future_share"], valid_mask=seq_mask, rl_target=rl_target)
            loss_pc_dream, _ = power_critic_loss(modules["power_critic"], z_seq_det, batch["win"], batch["future_share"], valid_mask=seq_mask, rl_target=rl_target)
            loss_pc = 0.5 * loss_pc_real + 0.5 * loss_pc_dream
            opt_pc.zero_grad(set_to_none=True)
            loss_pc.backward()
            torch.nn.utils.clip_grad_norm_(modules["power_critic"].parameters(), 1.0)
            opt_pc.step()
            sched_pc.step()

            # 3. ConfidenceCritic: exact dream-vs-reality error targets + 25% corrupted OOD negatives
            c_true = confidence_targets(z_hats_det, z_true_fut)                    # (B, H)
            n_bad = max(1, B // 4)
            z_bad, a_bad, c_bad = make_corrupted_rollouts(z_seq_det[:n_bad], a_seq_det[:n_bad])
            z_cc = torch.cat([z_seq_det, z_bad], dim=0)                            # (B+nb, H+1, 256)
            a_cc = torch.cat([a_seq_det, a_bad], dim=0)                            # (B+nb, H+1, 64)
            c_cc = torch.cat([c_true, c_bad], dim=0)                               # (B+nb, H)
            v_cc = torch.cat([valid, valid[:n_bad]], dim=0)                        # (B+nb, H)

            loss_cc, _ = confidence_critic_loss(modules["confidence_critic"], z_cc, a_cc, c_cc, v_cc)
            opt_cc.zero_grad(set_to_none=True)
            loss_cc.backward()
            torch.nn.utils.clip_grad_norm_(modules["confidence_critic"].parameters(), 1.0)
            opt_cc.step()
            sched_cc.step()

            if step % 500 == 0 or step == args.stage3_steps:
                rate = 500 * args.batch_size / max(time.time() - started, 1e-6)
                v = eval_world_and_critics(sensory, modules, val_anchor_batches, device)
                print(
                    f"  [S3 {step:4d}/{args.stage3_steps}] VAL wm={v['wm_mse']:.3f} act={v['wm_act']:.3f} | "
                    f"h1 true={v['h1_true']:.3f} hold={v['h1_hold']:.3f} wrong={v['h1_wrong']:.3f} | "
                    f"pc_acc={v['pc_acc']:.3f} | cf_mae={v['cf_mae']:.3f} (real={v['cf_real']:.2f} vs bad={v['cf_bad']:.2f})  ({rate:.0f} samp/s)",
                    flush=True,
                )
                started = time.time()

    save_bootstrap(
        args.out,
        args.sensory,
        sensory.config,
        modules,
        {"stage1": args.stage1_steps, "stage2": args.stage2_steps, "stage3": args.stage3_steps},
    )


if __name__ == "__main__":
    main()
