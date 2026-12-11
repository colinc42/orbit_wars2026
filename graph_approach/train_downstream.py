"""Train downstream latent modules on top of the frozen streaming `LGNV1GraphEncoder`.

Reuses `Critic` (`critic.py`) and `ActionProposer` (`policy.py`) from the root
repo, plus trains the action-conditioned `LatentWorldModel` (`world_model.py`).
Every stage warms up the frozen `LGNV1GraphEncoder` over consecutive turns so
downstream heads train on genuine closed-loop thalamocortical representations.

Examples:
    .venv\\Scripts\\python graph_approach/train_downstream.py --stage critic --steps 6000
    .venv\\Scripts\\python graph_approach/train_downstream.py --stage policy --steps 8000
    .venv\\Scripts\\python graph_approach/train_downstream.py --stage world_model --steps 8000
    .venv\\Scripts\\python graph_approach/train_downstream.py --stage all

Note: `--stage policy` and `--stage world_model` require precomputed action targets:
    .venv\\Scripts\\python precompute.py --targets --workers 8
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

_GRAPH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _GRAPH_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from critic import Critic, _ema_update, critic_loss
from graph_approach.graph_encoder import load_graph_encoder
from graph_approach.seq_dataset import TrajectoryDataset, collate_windows
from graph_approach.world_model import LatentWorldModel, world_model_loss
from policy import STRONG_AGENTS, ActionProposer, policy_loss
from functions.nn_utils import autocast, default_precision, to_device

REPLAYS = _REPO_ROOT / "replay_memory"
CKPT_DIR = _GRAPH_DIR / "checkpoints"
DEFAULT_ENCODER = CKPT_DIR / "graph_encoder.pt"


def _frozen_encoder(path, device):
    encoder = load_graph_encoder(path, device=device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def _last_step_slice(batch):
    """Extract the warmed-up final turn `t = -1` from a `(B, W, ...)` window batch."""
    out = {}
    for k, v in batch.items():
        if k.startswith("next_") or k in ("dt", "done"):
            out[k] = v
        elif torch.is_tensor(v) and v.ndim >= 2:
            out[k] = v[:, -1]
        else:
            out[k] = v
    return out


# -----------------------------------------------------------------------------
# Stage 1: Limbic Critic (reused `critic.Critic` on warmed-up streaming z_global)
# -----------------------------------------------------------------------------

@torch.no_grad()
def _eval_critic(encoder, critic, batches, device, precision):
    critic.eval()
    win_bce = val_mse = share_mse = acc = 0.0
    for batch in batches:
        batch = to_device(batch, device)
        with autocast(device, precision):
            _, z_gs, _, _ = encoder.forward_sequence(batch)
            out = critic(z_gs[:, -1].float())
        win = batch["win"][:, -1].float()
        win_bce += F.binary_cross_entropy_with_logits(out["win_logit"], win).item()
        val_mse += F.mse_loss(out["value"], 2.0 * win - 1.0).item()
        share_mse += F.mse_loss(out["share"], batch["future_share"][:, -1].float()).item()
        acc += ((out["win_logit"] > 0) == (win > 0.5)).float().mean().item()
    critic.train()
    n = len(batches)
    return {"win_bce": win_bce / n, "win_acc": acc / n, "val_mse": val_mse / n, "share_rmse": (share_mse / n) ** 0.5}


def train_critic(encoder, args, device, precision):
    critic = Critic(d=encoder.d, hidden=args.critic_hidden).to(device)
    target_critic = copy.deepcopy(critic).eval()
    optimizer = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    n_params = sum(p.numel() for p in critic.parameters())
    print(f"[critic] Critic ({n_params:,} params, frozen LGN-V1 d={encoder.d}, warmup={args.warmup}) on {device}", flush=True)

    val_ds = TrajectoryDataset(args.replays, "validation", window=args.warmup, td_horizons=(args.td_horizon,), seed=1)
    val_loader = iter(DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate_windows, num_workers=0))
    val_batches = [next(val_loader) for _ in range(10)]

    train_ds = TrajectoryDataset(args.replays, "train", window=args.warmup, td_horizons=(args.td_horizon,), seed=0)
    train_loader = iter(
        DataLoader(
            train_ds,
            batch_size=args.batch_size,
            collate_fn=collate_windows,
            num_workers=args.workers,
            pin_memory=device == "cuda",
        )
    )

    started = time.time()
    for step in range(1, args.steps + 1):
        batch = to_device(next(train_loader), device)
        next_seq = {
            "planets": batch["next_planets"],
            "pmask": batch["next_pmask"],
            "pids": batch["next_pids"],
            "global": batch["next_global"],
        }
        with torch.no_grad(), autocast(device, precision):
            _, z_gs, _, _ = encoder.forward_sequence(batch)                        # (B, W, d)
            _, z_next_gs, _, _ = encoder.forward_sequence(next_seq)                # (B, W, d)

        z_t = z_gs[:, -1].float()                                                  # (B, d)
        z_next = z_next_gs[:, -1].float()                                          # (B, d)
        step_batch = _last_step_slice(batch)

        loss, parts = critic_loss(critic, target_critic, z_t, z_next, step_batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        _ema_update(target_critic, critic)

        if step % 200 == 0:
            rate = 200 * args.batch_size / max(time.time() - started, 1e-6)
            print(
                f"[critic] step {step:5d}  loss {loss.item():.4f}  "
                f"(win {parts['win']:.4f}  val {parts['val']:.4f}  share {parts['share']:.4f})  {rate:.0f} samp/s",
                flush=True,
            )
            started = time.time()
        if step % 1000 == 0 or step == args.steps:
            m = _eval_critic(encoder, critic, val_batches, device, precision)
            print(
                f"[critic] step {step:5d}  VAL  win_bce {m['win_bce']:.4f}  win_acc {m['win_acc']:.3f}  "
                f"val_mse {m['val_mse']:.4f}  share_rmse {m['share_rmse']:.4f}",
                flush=True,
            )

    out_path = Path(args.critic_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": critic.config, "critic": critic.state_dict(), "step": args.steps}, out_path)
    print(f"saved critic to {out_path}", flush=True)


# -----------------------------------------------------------------------------
# Stage 2: Motor Cortex (reused `policy.ActionProposer` on warmed-up latents)
# -----------------------------------------------------------------------------

@torch.no_grad()
def _eval_policy(encoder, policy, batches, device, precision):
    policy.eval()
    sums = {}
    for batch in batches:
        batch = to_device(batch, device)
        with autocast(device, precision):
            z_ls, z_gs, _, _ = encoder.forward_sequence(batch)
        step_batch = _last_step_slice(batch)
        _, parts = policy_loss(policy, z_ls[:, -1].float(), z_gs[:, -1].float(), step_batch)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
    policy.train()
    n = len(batches)
    return {k: v / n for k, v in sums.items()}


def train_policy(encoder, args, device, precision):
    policy = ActionProposer(d=encoder.d).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    n_params = sum(p.numel() for p in policy.parameters())
    print(f"[policy] ActionProposer ({n_params:,} params, frozen LGN-V1 d={encoder.d}, warmup={args.warmup}) on {device}", flush=True)

    ds_kwargs = dict(
        window=args.warmup,
        include_targets=True,
        winners_only=True,
        allowed_agents=STRONG_AGENTS,
        max_noise=args.max_noise,
    )
    val_ds = TrajectoryDataset(args.replays, "validation", seed=1, **ds_kwargs)
    val_loader = iter(DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate_windows, num_workers=0))
    val_batches = [next(val_loader) for _ in range(10)]

    train_ds = TrajectoryDataset(args.replays, "train", seed=0, **ds_kwargs)
    train_loader = iter(
        DataLoader(
            train_ds,
            batch_size=args.batch_size,
            collate_fn=collate_windows,
            num_workers=args.workers,
            pin_memory=device == "cuda",
        )
    )

    started = time.time()
    for step in range(1, args.steps + 1):
        batch = to_device(next(train_loader), device)
        with torch.no_grad(), autocast(device, precision):
            z_ls, z_gs, _, _ = encoder.forward_sequence(batch)                     # (B, W, 44, d), (B, W, d)

        step_batch = _last_step_slice(batch)
        loss, parts = policy_loss(policy, z_ls[:, -1].float(), z_gs[:, -1].float(), step_batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0:
            rate = 200 * args.batch_size / max(time.time() - started, 1e-6)
            print(
                f"[policy] step {step:5d}  loss {loss.item():.4f}  "
                f"(gate {parts['gate']:.3f}  ptr {parts['ptr']:.3f} [{parts['ptr_acc']:.2f}]  "
                f"frac {parts['frac']:.3f} [{parts['frac_acc']:.2f}])  {rate:.0f} samp/s",
                flush=True,
            )
            started = time.time()
        if step % 1000 == 0 or step == args.steps:
            m = _eval_policy(encoder, policy, val_batches, device, precision)
            print(
                f"[policy] step {step:5d}  VAL  gate {m['gate']:.3f}  ptr {m['ptr']:.3f} (acc {m['ptr_acc']:.3f})  "
                f"frac {m['frac']:.3f} (acc {m['frac_acc']:.3f})",
                flush=True,
            )

    out_path = Path(args.policy_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": policy.config, "policy": policy.state_dict(), "step": args.steps}, out_path)
    print(f"saved policy to {out_path}", flush=True)


# -----------------------------------------------------------------------------
# Stage 3: Prefrontal Cortex (Action-Conditioned Latent World Model)
# -----------------------------------------------------------------------------

@torch.no_grad()
def _eval_world_model(encoder, wm, batches, warmup, device, precision):
    wm.eval()
    sums = {}
    for batch in batches:
        batch = to_device(batch, device)
        with autocast(device, precision):
            z_ls, z_gs, _, _ = encoder.forward_sequence(batch)
        _, parts = world_model_loss(wm, z_ls.float(), z_gs.float(), batch, warmup_steps=warmup)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
    wm.train()
    n = len(batches)
    return {k: v / n for k, v in sums.items()}


def train_world_model(encoder, args, device, precision):
    wm = LatentWorldModel(d=encoder.d, n_heads=encoder.n_heads).to(device)
    optimizer = torch.optim.AdamW(wm.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    total_window = args.warmup + args.rollout_horizon
    n_params = sum(p.numel() for p in wm.parameters())
    print(
        f"[world_model] LatentWorldModel ({n_params:,} params, frozen LGN-V1 d={encoder.d}, "
        f"warmup={args.warmup}, horizon={args.rollout_horizon}) on {device}",
        flush=True,
    )

    val_ds = TrajectoryDataset(args.replays, "validation", window=total_window, include_targets=True, seed=1)
    val_loader = iter(DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate_windows, num_workers=0))
    val_batches = [next(val_loader) for _ in range(10)]

    train_ds = TrajectoryDataset(args.replays, "train", window=total_window, include_targets=True, seed=0)
    train_loader = iter(
        DataLoader(
            train_ds,
            batch_size=args.batch_size,
            collate_fn=collate_windows,
            num_workers=args.workers,
            pin_memory=device == "cuda",
        )
    )

    started = time.time()
    for step in range(1, args.steps + 1):
        batch = to_device(next(train_loader), device)
        with torch.no_grad(), autocast(device, precision):
            z_ls, z_gs, _, _ = encoder.forward_sequence(batch)                     # (B, W+H, 44, d), (B, W+H, d)

        loss, parts = world_model_loss(wm, z_ls.float(), z_gs.float(), batch, warmup_steps=args.warmup)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0:
            rate = 200 * args.batch_size / max(time.time() - started, 1e-6)
            print(
                f"[world_model] step {step:5d}  loss {loss.item():.4f}  "
                f"(glob {parts['z_glob']:.4f}  delta {parts['z_delta']:.4f}  "
                f"loc {parts['z_loc']:.4f}  share {parts['share']:.4f}  cos {parts['cos']:.3f})  {rate:.0f} seq/s",
                flush=True,
            )
            started = time.time()
        if step % 1000 == 0 or step == args.steps:
            m = _eval_world_model(encoder, wm, val_batches, args.warmup, device, precision)
            print(
                f"[world_model] step {step:5d}  VAL  glob {m['z_glob']:.4f}  delta {m['z_delta']:.4f}  "
                f"loc {m['z_loc']:.4f}  share {m['share']:.4f}  cos {m['cos']:.3f}",
                flush=True,
            )

    out_path = Path(args.world_model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": wm.config, "world_model": wm.state_dict(), "step": args.steps}, out_path)
    print(f"saved world_model to {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("critic", "policy", "world_model", "all"), required=True)
    ap.add_argument("--replays", default=str(REPLAYS))
    ap.add_argument("--encoder", default=str(DEFAULT_ENCODER))
    ap.add_argument("--critic-out", default=str(CKPT_DIR / "critic.pt"))
    ap.add_argument("--policy-out", default=str(CKPT_DIR / "policy.pt"))
    ap.add_argument("--world-model-out", default=str(CKPT_DIR / "world_model.pt"))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3, help="consecutive warm-up turns for LGN-V1 temporal state")
    ap.add_argument("--td-horizon", type=int, default=10, help="n-step TD lookahead for critic")
    ap.add_argument("--rollout-horizon", type=int, default=5, help="autoregressive rollout steps for world model")
    ap.add_argument("--critic-hidden", type=int, default=256)
    ap.add_argument("--max-noise", type=float, default=0.05)
    ap.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = default_precision(device) if args.precision == "auto" else args.precision
    if precision == "bf16" and device == "cuda":
        torch.set_float32_matmul_precision("high")

    encoder = _frozen_encoder(args.encoder, device)
    stages = ("critic", "policy", "world_model") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "critic":
            train_critic(encoder, args, device, precision)
        elif stage == "policy":
            train_policy(encoder, args, device, precision)
        elif stage == "world_model":
            train_world_model(encoder, args, device, precision)


if __name__ == "__main__":
    main()
