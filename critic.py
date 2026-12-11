"""Limbic / Valuation System (Critic): scores board states purely in latent space.

Maps frozen `z_global (B, d)` -> scalar state value `V(z)` and win probability.
Operates strictly in representation space (never reads raw game features).

Training objective (using pairs `(z_t, z_{t+k})` from `SequenceDataset`):
  - `win_logit`: binary cross-entropy against true game outcome `win`
  - `value` in [-1, 1]: MSE against a blend of true outcome (2*win - 1) and
    discounted n-step TD bootstrap from a slow EMA target critic `gamma^k * V_bar(z_{t+k})`
  - `share` in [0, 1]: auxiliary 50-turn ship share prediction for smooth calibration

Run training:
    .venv\\Scripts\\python critic.py --steps 6000 --workers 6
"""

import argparse
import copy
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from functions.nn_utils import D_MODEL

ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "replay_memory"
DEFAULT_ENCODER = ROOT / "planner_approach" / "checkpoints" / "encoder.pt"
DEFAULT_OUT = ROOT / "planner_approach" / "checkpoints" / "critic.pt"


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.net(x)


class Critic(nn.Module):
    """Lightweight latent-space valuation network: `z_global (B, d) -> value & win_logit`."""

    def __init__(self, d=D_MODEL, hidden=256):
        super().__init__()
        self.config = {"d": d, "hidden": hidden}
        self.stem = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.block1 = ResBlock(hidden)
        self.block2 = ResBlock(hidden)
        self.norm = nn.LayerNorm(hidden)
        self.win_head = nn.Linear(hidden, 1)
        self.value_head = nn.Linear(hidden, 1)
        self.share_head = nn.Linear(hidden, 1)

    def forward(self, z_global):
        """z_global: (B, d) -> dict of (B,) tensors: win_logit, value [-1,1], share [0,1]."""
        h = self.norm(self.block2(self.block1(self.stem(z_global))))  # (B, hidden)
        return {
            "win_logit": self.win_head(h).squeeze(-1),                # (B,)
            "value": torch.tanh(self.value_head(h).squeeze(-1)),      # (B,) in [-1, 1]
            "share": torch.sigmoid(self.share_head(h).squeeze(-1)),   # (B,) in [0, 1]
        }

    def score(self, z_global):
        """Scalar desirability score in [-1, 1] used by the latent-space planner."""
        return self.forward(z_global)["value"]


def load_critic(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    critic = Critic(**ckpt["config"]).to(device)
    critic.load_state_dict(ckpt["critic"])
    critic.eval()
    return critic


def _ema_update(target, source, tau=0.01):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.mul_(1.0 - tau).add_(sp, alpha=tau)


def critic_loss(critic, target_critic, z_t, z_next, batch, gamma=0.995, td_weight=0.5):
    """Combined outcome + n-step TD(lambda) loss on frozen latent states."""
    out = critic(z_t)
    win = batch["win"].float()                                        # (B,) in {0, 1}
    outcome = 2.0 * win - 1.0                                         # (B,) in {-1, +1}
    future_share = batch["future_share"].float()                      # (B,) in [0, 1]
    dt = batch["dt"].float()                                          # (B,) turns to z_next
    done = batch["done"].float()                                      # (B,) 1.0 if z_next is terminal

    with torch.no_grad():
        v_next = target_critic(z_next)["value"]                       # (B,)
        td_target = done * outcome + (1.0 - done) * (gamma ** dt) * v_next
        v_target = (1.0 - td_weight) * outcome + td_weight * td_target

    win_loss = F.binary_cross_entropy_with_logits(out["win_logit"], win)
    val_loss = F.mse_loss(out["value"], v_target)
    share_loss = F.mse_loss(out["share"], future_share)
    total = win_loss + 2.0 * val_loss + 4.0 * share_loss
    return total, {"win": win_loss.item(), "val": val_loss.item(), "share": share_loss.item()}


@torch.no_grad()
def evaluate(encoder, critic, batches, device):
    critic.eval()
    win_bce = val_mse = share_mse = acc = 0.0
    for batch in batches:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        _, z_t = encoder(batch)
        out = critic(z_t)
        win = batch["win"].float()
        win_bce += F.binary_cross_entropy_with_logits(out["win_logit"], win).item()
        val_mse += F.mse_loss(out["value"], 2.0 * win - 1.0).item()
        share_mse += F.mse_loss(out["share"], batch["future_share"].float()).item()
        acc += ((out["win_logit"] > 0) == (win > 0.5)).float().mean().item()
    critic.train()
    n = len(batches)
    return {"win_bce": win_bce / n, "win_acc": acc / n, "val_mse": val_mse / n, "share_rmse": (share_mse / n) ** 0.5}


def main():
    from functions.dataset import SequenceDataset, collate
    from planner_approach.encoder import load_encoder

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replays", default=str(REPLAYS))
    ap.add_argument("--encoder", default=str(DEFAULT_ENCODER))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--td-horizon", type=int, default=10)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_encoder(args.encoder, device=device)
    for p in encoder.parameters():
        p.requires_grad_(False)

    critic = Critic(d=encoder.d, hidden=args.hidden).to(device)
    target_critic = copy.deepcopy(critic).eval()
    optimizer = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    n_params = sum(p.numel() for p in critic.parameters())
    print(f"Critic ({n_params:,} params, frozen encoder d={encoder.d}) on {device}", flush=True)

    val_ds = SequenceDataset(args.replays, "validation", horizons=(args.td_horizon,), seed=1)
    val_loader = iter(DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=0))
    val_batches = [next(val_loader) for _ in range(12)]

    train_ds = SequenceDataset(args.replays, "train", horizons=(args.td_horizon,), seed=0)
    train_loader = iter(
        DataLoader(train_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers, pin_memory=device == "cuda")
    )

    started = time.time()
    for step in range(1, args.steps + 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in next(train_loader).items()}
        next_batch = {"planets": batch["next_planets"], "pmask": batch["next_pmask"], "global": batch["next_global"]}
        with torch.no_grad():
            _, z_t = encoder(batch)                                   # (B, d)
            _, z_next = encoder(next_batch)                           # (B, d)

        loss, parts = critic_loss(critic, target_critic, z_t, z_next, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        _ema_update(target_critic, critic)

        if step % 200 == 0:
            rate = 200 * args.batch_size / max(time.time() - started, 1e-6)
            print(
                f"step {step:5d}  loss {loss.item():.4f}  "
                f"(win {parts['win']:.4f}  val {parts['val']:.4f}  share {parts['share']:.4f})  {rate:.0f} samp/s",
                flush=True,
            )
            started = time.time()
        if step % 1000 == 0 or step == args.steps:
            m = evaluate(encoder, critic, val_batches, device)
            print(
                f"step {step:5d}  VAL  win_bce {m['win_bce']:.4f}  win_acc {m['win_acc']:.3f}  "
                f"val_mse {m['val_mse']:.4f}  share_rmse {m['share_rmse']:.4f}",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": critic.config, "critic": critic.state_dict(), "step": args.steps}, out_path)
    print(f"saved critic to {out_path}", flush=True)


if __name__ == "__main__":
    main()
