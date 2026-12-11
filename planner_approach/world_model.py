"""Prefrontal Cortex (Action-Conditioned World Model): latent-space imagination.

Operates strictly in representation space (never reads raw game states):
  1. `ActionEncoder` encodes a proposed turn action `a_t` (which owned planets
     launch, their target slots, and fleet fractions) purely from frozen
     per-planet embeddings `z_local (B, 44, d)`.
  2. `WorldModel` uses a 2-layer action-conditioned LSTM to roll `z_global (B, d)`
     forward across multiple horizons `HORIZONS = (1, 2, 3, 5, 10, 25)`, predicting
     normalized future latent board states `z_hat (B, 6, d)`.

Anti-collapse & action-conditioning safeguards:
  - Targets come from the frozen `StateEncoder` (prevents representation collapse).
  - Supervises both `z_hat` MSE and `delta = z_hat - z_t` cosine direction
    (prevents copying `z_t` as a shortcut).
  - Includes a frozen-Critic value-alignment loss so imagined futures stay
    calibrated along the exact directions scored by `Critic`.
  - Validation explicitly reports counterfactual action sensitivity:
    true action `a_true` vs. `HOLD` vs. shuffled wrong actions.

Train:
    .venv\\Scripts\\python planner_approach/world_model.py --steps 3500 --batch-size 128 --workers 4
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

_PLANNER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PLANNER_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from critic import load_critic
from functions.dataset import DEFAULT_HORIZONS, MultiHorizonDataset, collate
from functions.nn_utils import D_MODEL, mlp
from planner_approach.encoder import load_encoder

REPLAYS = _REPO_ROOT / "replay_memory"
DEFAULT_ENCODER = _PLANNER_DIR / "checkpoints" / "encoder.pt"
DEFAULT_CRITIC = _PLANNER_DIR / "checkpoints" / "critic.pt"
DEFAULT_OUT = _PLANNER_DIR / "checkpoints" / "world_model.pt"


class ActionEncoder(nn.Module):
    """Encode a turn's launch plan purely from frozen planet embeddings `z_local`."""

    def __init__(self, d=D_MODEL):
        super().__init__()
        self.d = d
        # Per-launch features: [z_src, z_tgt, z_tgt - z_src, launch_frac] -> (3*d + 1)
        self.launch_mlp = mlp(3 * d + 1, 2 * d, d)
        # Pooled features: [sum_u, max_u, log1p(n_launches)] -> (2*d + 1)
        self.out_mlp = mlp(2 * d + 1, 2 * d, d)
        self.hold_embed = nn.Parameter(0.02 * torch.randn(d))
        self.norm = nn.LayerNorm(d)

    def forward(self, z_local, act_mask, target_slot, launch_frac):
        """
        Args:
            z_local:     (B, 44, d) frozen per-planet embeddings
            act_mask:    (B, 44) bool, True where slot i launches at a valid target
            target_slot: (B, 44) int64, target slot in 0..43 (or -1 if not launching)
            launch_frac: (B, 44) float32 in [0, 1]
        Returns:
            e_act:       (B, d) compact action embedding
        """
        B, N, D = z_local.shape
        act_mask = act_mask.bool() & (target_slot >= 0)                                # (B, 44)
        safe_tgt = target_slot.clamp(min=0, max=N - 1)                                 # (B, 44)
        z_tgt = torch.gather(z_local, 1, safe_tgt.unsqueeze(-1).expand(B, N, D))       # (B, 44, d)

        pair = torch.cat(
            [z_local, z_tgt, z_tgt - z_local, launch_frac.float().unsqueeze(-1)],
            dim=-1,
        )                                                                              # (B, 44, 3*d + 1)
        u = self.launch_mlp(pair)                                                      # (B, 44, d)

        m = act_mask.unsqueeze(-1).to(u.dtype)                                         # (B, 44, 1)
        n_launches = m.sum(dim=1)                                                      # (B, 1)
        any_launch = n_launches > 0.5                                                  # (B, 1) bool

        u_sum = (u * m).sum(dim=1) / 2.0                                               # (B, d)
        u_max = u.masked_fill(~act_mask.unsqueeze(-1), -1e9).max(dim=1).values         # (B, d)
        u_max = torch.where(any_launch, u_max, torch.zeros_like(u_max))

        pooled = self.out_mlp(torch.cat([u_sum, u_max, torch.log1p(n_launches)], dim=-1))  # (B, d)
        e_act = torch.where(any_launch, pooled, self.hold_embed.unsqueeze(0).expand(B, D))
        return self.norm(e_act)                                                        # (B, d)


class WorldModel(nn.Module):
    """Multi-horizon action-conditioned LSTM rolling `z_global` forward in latent space."""

    def __init__(self, d=D_MODEL, hidden=256, n_layers=2, horizons=DEFAULT_HORIZONS):
        super().__init__()
        self.d = d
        self.hidden = hidden
        self.n_layers = n_layers
        self.horizons = tuple(horizons)
        self.config = {
            "d": d,
            "hidden": hidden,
            "n_layers": n_layers,
            "horizons": list(self.horizons),
        }

        self.action_encoder = ActionEncoder(d)
        self.horizon_embed = nn.Embedding(len(self.horizons), d)

        # Initialize LSTM hidden/cell state from current latent state + action.
        self.init_h = mlp(2 * d, hidden, n_layers * hidden)
        self.init_c = mlp(2 * d, hidden, n_layers * hidden)
        self.step_in = mlp(3 * d, hidden, d)
        self.lstm = nn.LSTM(d, hidden, num_layers=n_layers, batch_first=True)
        self.delta_head = mlp(hidden, hidden, d)
        self.out_norm = nn.LayerNorm(d)

    def encode_action(self, z_local, act_mask, target_slot, launch_frac):
        return self.action_encoder(z_local, act_mask, target_slot, launch_frac)        # (B, d)

    def rollout_from_action_embed(self, z_global, e_act):
        """Roll `z_global (B, d)` + `e_act (B, d)` across all horizons -> `z_hats (B, H, d)`."""
        B = z_global.size(0)
        cond = torch.cat([z_global, e_act], dim=-1)                                    # (B, 2*d)
        h = self.init_h(cond).view(B, self.n_layers, self.hidden).transpose(0, 1).contiguous()
        c = self.init_c(cond).view(B, self.n_layers, self.hidden).transpose(0, 1).contiguous()

        z_curr = z_global                                                              # (B, d)
        preds = []
        for idx in range(len(self.horizons)):
            h_emb = self.horizon_embed.weight[idx].unsqueeze(0).expand(B, self.d)      # (B, d)
            step_x = self.step_in(torch.cat([z_curr, e_act, h_emb], dim=-1)).unsqueeze(1)  # (B, 1, d)
            out, (h, c) = self.lstm(step_x, (h, c))                                    # (B, 1, hidden)
            delta = self.delta_head(out.squeeze(1))                                    # (B, d)
            z_curr = self.out_norm(z_curr + delta)                                     # (B, d)
            preds.append(z_curr)
        return torch.stack(preds, dim=1)                                               # (B, H, d)

    def forward(self, z_local, z_global, act_mask, target_slot, launch_frac):
        """Predict imagined future global states `z_hats (B, H, d)` for a proposed action."""
        e_act = self.encode_action(z_local, act_mask, target_slot, launch_frac)        # (B, d)
        return self.rollout_from_action_embed(z_global, e_act)                         # (B, H, d)


def load_world_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = dict(ckpt["config"])
    cfg["horizons"] = tuple(cfg["horizons"])
    model = WorldModel(**cfg).to(device)
    model.load_state_dict(ckpt["world_model"])
    model.eval()
    return model


# -----------------------------------------------------------------------------
# Training & Counterfactual Action-Sensitivity Diagnostics
# -----------------------------------------------------------------------------

@torch.no_grad()
def _encode_future_batch(encoder, batch):
    """Encode `(B, H, 44, 146)` future states with the frozen encoder -> `z_true (B, H, d)`."""
    B, H = batch["fut_planets"].shape[:2]
    flat = {
        "planets": batch["fut_planets"].reshape(B * H, 44, -1),
        "pmask": batch["fut_pmask"].reshape(B * H, 44),
        "global": batch["fut_global"].reshape(B * H, -1),
    }
    _, z_flat = encoder(flat)                                                          # (B*H, d)
    return z_flat.view(B, H, -1)                                                       # (B, H, d)


def world_model_loss(model, critic, z_local, z_t, z_true, batch):
    """Multi-horizon latent MSE + delta cosine direction + frozen-Critic value alignment."""
    act_mask = batch["owned_mask"].bool() & (batch["target_slot"].long() >= 0)         # (B, 44)
    z_hat = model(z_local, z_t, act_mask, batch["target_slot"].long(), batch["launch_frac"].float())  # (B, H, d)

    valid = batch["fut_valid"].bool()                                                  # (B, H)
    if not valid.any():
        zero = z_hat.sum() * 0.0
        return zero, {"mse": 0.0, "dcos": 0.0, "val": 0.0, "share": 0.0}

    # 1. Latent MSE over valid future horizons
    sq_err = (z_hat - z_true).pow(2).mean(dim=-1)                                      # (B, H)
    mse_loss = sq_err[valid].mean()

    # 2. Delta direction cosine loss (prevents identity shortcut z_hat == z_t)
    d_hat = z_hat - z_t.unsqueeze(1)                                                   # (B, H, d)
    d_true = z_true - z_t.unsqueeze(1)                                                 # (B, H, d)
    moved = valid & (d_true.norm(dim=-1) > 0.25)                                       # (B, H)
    if moved.any():
        dcos_loss = (1.0 - F.cosine_similarity(d_hat[moved], d_true[moved], dim=-1)).mean()
    else:
        dcos_loss = z_hat.sum() * 0.0

    # 3. Frozen-Critic alignment so imagined states stay calibrated for planning
    B, H, D = z_hat.shape
    c_hat = critic(z_hat.reshape(B * H, D))
    with torch.no_grad():
        c_true = critic(z_true.reshape(B * H, D))
    v_mask = valid.reshape(B * H)
    val_loss = F.mse_loss(c_hat["value"][v_mask], c_true["value"][v_mask])
    share_loss = F.mse_loss(c_hat["share"][v_mask], c_true["share"][v_mask])

    total = mse_loss + 0.5 * dcos_loss + 4.0 * val_loss + 4.0 * share_loss
    return total, {
        "mse": mse_loss.item(),
        "dcos": dcos_loss.item(),
        "val": val_loss.item(),
        "share": share_loss.item(),
    }


@torch.no_grad()
def evaluate(encoder, critic, model, batches, device):
    """Evaluate multi-horizon accuracy + counterfactual action sensitivity (true vs HOLD vs wrong)."""
    model.eval()
    sums = {"mse": 0.0, "dcos": 0.0, "val": 0.0, "mse_h1": 0.0, "mse_h25": 0.0}
    act_true_mse = act_hold_mse = act_wrong_mse = 0.0
    act_true_val = act_hold_val = 0.0
    n_act_batches = 0

    for batch in batches:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        z_local, z_t = encoder(batch)                                                  # (B, 44, d), (B, d)
        z_true = _encode_future_batch(encoder, batch)                                  # (B, H, d)
        act_mask = batch["owned_mask"].bool() & (batch["target_slot"].long() >= 0)     # (B, 44)
        valid = batch["fut_valid"].bool()                                              # (B, H)

        _, parts = world_model_loss(model, critic, z_local, z_t, z_true, batch)
        for k in ("mse", "dcos", "val"):
            sums[k] += parts[k]

        z_hat = model(z_local, z_t, act_mask, batch["target_slot"].long(), batch["launch_frac"].float())
        sq = (z_hat - z_true).pow(2).mean(dim=-1)                                      # (B, H)
        sums["mse_h1"] += sq[:, 0][valid[:, 0]].mean().item()
        sums["mse_h25"] += sq[:, -1][valid[:, -1]].mean().item() if valid[:, -1].any() else sq[:, -1].mean().item()

        # Counterfactual action sensitivity on turns where the player actually launched!
        launched_turn = act_mask.any(dim=1) & valid[:, 0]                              # (B,)
        if launched_turn.any():
            n_act_batches += 1
            zero_mask = torch.zeros_like(act_mask)
            z_hold = model(z_local, z_t, zero_mask, batch["target_slot"].long(), batch["launch_frac"].float())
            # Roll actions across batch for a mismatched "wrong action" baseline
            e_wrong = torch.roll(
                model.encode_action(z_local, act_mask, batch["target_slot"].long(), batch["launch_frac"].float()),
                shifts=1,
                dims=0,
            )
            z_wrong = model.rollout_from_action_embed(z_t, e_wrong)

            # Check 1-step (immediate forecast causal impact) and mean-horizon accuracy
            act_true_mse += (z_hat[launched_turn, 0] - z_true[launched_turn, 0]).pow(2).mean().item()
            act_hold_mse += (z_hold[launched_turn, 0] - z_true[launched_turn, 0]).pow(2).mean().item()
            act_wrong_mse += (z_wrong[launched_turn, 0] - z_true[launched_turn, 0]).pow(2).mean().item()

            v_true = critic.score(z_true[launched_turn, 0])
            act_true_val += F.mse_loss(critic.score(z_hat[launched_turn, 0]), v_true).item()
            act_hold_val += F.mse_loss(critic.score(z_hold[launched_turn, 0]), v_true).item()

    model.train()
    n = len(batches)
    out = {k: v / n for k, v in sums.items()}
    if n_act_batches > 0:
        out["h1_true"] = act_true_mse / n_act_batches
        out["h1_hold"] = act_hold_mse / n_act_batches
        out["h1_wrong"] = act_wrong_mse / n_act_batches
        out["v1_true"] = act_true_val / n_act_batches
        out["v1_hold"] = act_hold_val / n_act_batches
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replays", default=str(REPLAYS))
    ap.add_argument("--encoder", default=str(DEFAULT_ENCODER))
    ap.add_argument("--critic", default=str(DEFAULT_CRITIC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_encoder(args.encoder, device=device)
    critic = load_critic(args.critic, device=device)
    for m in (encoder, critic):
        for p in m.parameters():
            p.requires_grad_(False)

    model = WorldModel(d=encoder.d, hidden=args.hidden, n_layers=args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"WorldModel ({n_params:,} params, horizons={model.horizons}) on {device}", flush=True)

    print("Drawing validation windows...", flush=True)
    val_ds = MultiHorizonDataset(args.replays, "validation", horizons=model.horizons, pool_size=24, seed=1)
    val_loader = iter(DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=0))
    val_batches = [next(val_loader) for _ in range(10)]

    train_ds = MultiHorizonDataset(args.replays, "train", horizons=model.horizons, pool_size=24, seed=0)
    train_loader = iter(
        DataLoader(train_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers, pin_memory=device == "cuda")
    )

    started = time.time()
    for step in range(1, args.steps + 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in next(train_loader).items()}
        with torch.no_grad():
            z_local, z_t = encoder(batch)                                              # (B, 44, d), (B, d)
            z_true = _encode_future_batch(encoder, batch)                              # (B, H, d)

        loss, parts = world_model_loss(model, critic, z_local, z_t, z_true, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0:
            rate = 100 * args.batch_size / max(time.time() - started, 1e-6)
            print(
                f"step {step:5d}  loss {loss.item():.4f}  "
                f"(mse {parts['mse']:.4f}  dcos {parts['dcos']:.3f}  val {parts['val']:.4f}  sh {parts['share']:.4f})  "
                f"{rate:.0f} win/s",
                flush=True,
            )
            started = time.time()
        if step % 500 == 0 or step == args.steps:
            m = evaluate(encoder, critic, model, val_batches, device)
            print(
                f"step {step:5d}  VAL  mse {m['mse']:.4f} (h1 {m['mse_h1']:.4f} / h25 {m['mse_h25']:.4f})  "
                f"dcos {m['dcos']:.3f}  val {m['val']:.4f}",
                flush=True,
            )
            if "h1_true" in m:
                print(
                    f"            ACTION CHECK (h=1): mse true={m['h1_true']:.4f} vs hold={m['h1_hold']:.4f} "
                    f"vs wrong={m['h1_wrong']:.4f} | val_mse true={m['v1_true']:.4f} vs hold={m['v1_hold']:.4f}",
                    flush=True,
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "world_model": model.state_dict(), "step": args.steps}, out_path)
    print(f"saved world model to {out_path}", flush=True)


if __name__ == "__main__":
    main()
