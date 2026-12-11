"""Motor Cortex (Action Proposer): per-planet pointer policy purely in latent space.

Takes frozen `(z_local (B, 44, d), z_global (B, d))` from `StateEncoder` and
predicts for every owned planet slot `i`:
  1. `gate_logits (B, 44)`       — probability of launching vs. holding
  2. `pointer_logits (B, 44, 44)` — attention score over target planet slots `j != i`
  3. `frac_logits (B, 44, 6)`     — discrete fleet fraction conditioned on `(src i, tgt j)`

Provides both:
  - `propose(...)`: generate K diverse candidate turn plans for latent-space lookahead
  - `ReactiveAgent`: standalone Kaggle-compatible agent (frozen encoder + proposer + targeting.py)

Train on winning strong-bot trajectories:
    .venv\\Scripts\\python policy.py --steps 8000 --workers 6
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from functions.features import obs_to_tokens, start_turns
from functions.nn_utils import D_MODEL, mlp
from functions.sim import P_ID, P_OWNER, P_SHIPS
from functions.targeting import TargetSolver

ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "replay_memory"
DEFAULT_ENCODER = ROOT / "planner_approach" / "checkpoints" / "encoder.pt"
DEFAULT_OUT = ROOT / "planner_approach" / "checkpoints" / "policy.pt"

FRACTIONS = (0.15, 0.30, 0.50, 0.70, 0.85, 1.00)
N_FRACTIONS = len(FRACTIONS)

# Strong, purposeful bots & high-level players to imitate
STRONG_AGENTS = (
    "kaggle-top10",
    "planner",
    "1step",
    "subham_v18",
    "subham_v16",
    "subham_v14",
    "neekhil_v2",
    "kvatsa5",
    "lead-sniper",
    "comet-chaser",
    "hunter",
    "economist",
    "weakest-first",
    "gang-up",
    "turtle",
    "doomstack",
    "starter",
)


def fraction_to_bin(frac):
    """Map continuous fraction tensor in [0, 1] to nearest index in FRACTIONS."""
    bins = torch.tensor(FRACTIONS, device=frac.device, dtype=frac.dtype)
    return (frac.unsqueeze(-1) - bins).abs().argmin(dim=-1)


class ActionProposer(nn.Module):
    """Per-planet Pointer/Attention policy operating strictly on frozen `(z_local, z_global)`."""

    def __init__(self, d=D_MODEL):
        super().__init__()
        self.d = d
        self.config = {"d": d}
        # Fuse global context into each planet embedding with a residual update.
        self.cond = mlp(2 * d, 2 * d, d)
        self.norm = nn.LayerNorm(d)

        self.gate_head = mlp(d, d, 1)
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.frac_head = mlp(2 * d, d, N_FRACTIONS)  # conditioned on [h_src, h_tgt]

    def encode_slots(self, z_local, z_global, pmask):
        """Condition per-planet embeddings on `z_global` -> `h (B, 44, d)`."""
        B, N, D = z_local.shape
        g = z_global.unsqueeze(1).expand(B, N, D)                      # (B, 44, d)
        h = self.norm(z_local + self.cond(torch.cat([z_local, g], dim=-1)))
        return h * pmask.unsqueeze(-1).to(h.dtype)                     # (B, 44, d)

    def forward(self, z_local, z_global, pmask, target_slots=None):
        """Predict gate logits, target pointer logits, and (optionally) target-conditioned fraction logits.

        Args:
            z_local:      (B, 44, d) frozen per-planet embeddings
            z_global:     (B, d)     frozen global embedding
            pmask:        (B, 44) bool
            target_slots: optional (B, 44) int64 target slot per source (used for frac_logits;
                          if None, uses argmax pointer target for each slot).
        """
        B, N, D = z_local.shape
        h = self.encode_slots(z_local, z_global, pmask)                # (B, 44, d)
        gate_logits = self.gate_head(h).squeeze(-1)                    # (B, 44)

        q, k = self.query(h), self.key(h)                              # (B, 44, d)
        ptr_logits = torch.einsum("bid,bjd->bij", q, k) / math.sqrt(D) # (B, 44, 44)
        eye = torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        invalid = (~pmask.unsqueeze(1).expand(B, N, N)) | eye          # cannot target pad or self
        ptr_logits = ptr_logits.masked_fill(invalid, -1e9)             # (B, 44, 44)

        if target_slots is None:
            tgt_idx = ptr_logits.argmax(dim=-1)                        # (B, 44)
        else:
            tgt_idx = target_slots.clamp(min=0)                        # (B, 44)
        h_tgt = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(B, N, D))  # (B, 44, d)
        frac_logits = self.frac_head(torch.cat([h, h_tgt], dim=-1))    # (B, 44, 6)

        return {"gate_logits": gate_logits, "ptr_logits": ptr_logits, "frac_logits": frac_logits, "h": h}

    @torch.no_grad()
    def propose(self, z_local, z_global, pmask, owned_mask, k=8, gate_threshold=0.20, temp=1.0):
        """Generate K candidate action plans for a SINGLE state (B = 1).

        Each candidate is a list of `(src_slot, tgt_slot, frac_float)` tuples:
          - candidate 0: deterministic greedy move
          - candidate 1: hold all (`[]`)
          - candidates 2..k-1: diverse stochastic samples (varying aggression + targets + fractions)
        """
        out = self.forward(z_local, z_global, pmask)
        h = out["h"][0]                                                # (44, d)
        gate_probs = torch.sigmoid(out["gate_logits"][0])              # (44,)
        ptr_logits = out["ptr_logits"][0]                              # (44, 44)
        owned_idx = owned_mask[0].nonzero(as_tuple=False).flatten().tolist()

        def pick_frac(src, tgt, sample=False):
            logits = self.frac_head(torch.cat([h[src], h[tgt]], dim=-1))
            if sample:
                idx = torch.distributions.Categorical(logits=logits / max(temp, 0.1)).sample().item()
            else:
                idx = logits.argmax().item()
            return FRACTIONS[idx]

        # Candidate 0: greedy
        greedy = []
        for s in owned_idx:
            if gate_probs[s].item() >= gate_threshold:
                t = ptr_logits[s].argmax().item()
                if pmask[0, t].item() and t != s:
                    greedy.append((s, t, pick_frac(s, t, sample=False)))

        candidates = [greedy]
        if k > 1:
            candidates.append([])  # always include "hold all"

        # Candidates 2..k-1: sampled tactical variations
        for c in range(2, k):
            # Vary gate aggression slightly across samples so we explore both quiet and bold turns.
            scale = 0.7 if c % 3 == 0 else (1.4 if c % 3 == 1 else 1.0)
            plan = []
            for s in owned_idx:
                p = min(0.95, gate_probs[s].item() * scale)
                if torch.rand(1).item() < p:
                    t = torch.distributions.Categorical(logits=ptr_logits[s] / max(temp, 0.1)).sample().item()
                    if pmask[0, t].item() and t != s:
                        plan.append((s, t, pick_frac(s, t, sample=True)))
            candidates.append(plan)

        return candidates


def load_policy(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    policy = ActionProposer(**ckpt["config"]).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    return policy


class ReactiveAgent:
    """Kaggle-compatible agent: frozen StateEncoder -> ActionProposer -> targeting.py.

    By default (`sample_gate=True`) samples each planet's launch gate from its
    calibrated Bernoulli probability (avoiding threshold deadlocks when launch
    probabilities sit around 0.10-0.25) while picking greedy argmax target and
    fleet fraction.
    """

    def __init__(self, encoder, policy, n_players=2, device="cpu", sample_gate=True, gate_threshold=0.20, seed=0):
        self.encoder = encoder.to(device).eval()
        self.policy = policy.to(device).eval()
        self.n_players = n_players
        self.device = device
        self.sample_gate = sample_gate
        self.gate_threshold = gate_threshold
        self.rng = np.random.default_rng(seed)
        self.turns = None

    def reset(self, seed=None):
        self.turns = None
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def __call__(self, obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else obs.step)
        player = int(obs["player"] if isinstance(obs, dict) else obs.player)
        planets = obs["planets"] if isinstance(obs, dict) else obs.planets
        if step == 0 or self.turns is None:
            self.turns = start_turns(planets, self.n_players)

        toks = obs_to_tokens(obs, self.n_players, turns=self.turns)
        pids = toks["pids"]                                            # (44,) int32
        by_id = {int(p[P_ID]): p for p in planets}

        owned_mask = np.zeros(len(pids), dtype=bool)
        for s, pid in enumerate(pids):
            if pid >= 0:
                p = by_id[int(pid)]
                if int(p[P_OWNER]) == player and p[P_SHIPS] > 0:
                    owned_mask[s] = True
        if not owned_mask.any():
            return []

        batch = {
            "planets": torch.from_numpy(toks["planets"]).unsqueeze(0).to(self.device),
            "pmask": torch.from_numpy(toks["pmask"]).unsqueeze(0).to(self.device),
            "global": torch.from_numpy(toks["global"]).unsqueeze(0).to(self.device),
        }
        z_local, z_global = self.encoder(batch)
        out = self.policy(z_local, z_global, batch["pmask"])
        gate_probs = torch.sigmoid(out["gate_logits"][0]).cpu().numpy()
        ptr_best = out["ptr_logits"][0].argmax(dim=-1).cpu().numpy()
        h = out["h"][0]

        solver = None
        moves = []
        for src_slot in np.flatnonzero(owned_mask):
            fire = (self.rng.random() < gate_probs[src_slot]) if self.sample_gate else (gate_probs[src_slot] >= self.gate_threshold)
            if not fire:
                continue
            tgt_slot = int(ptr_best[src_slot])
            if not toks["pmask"][tgt_slot] or tgt_slot == src_slot:
                continue
            fbin = int(self.policy.frac_head(torch.cat([h[src_slot], h[tgt_slot]], dim=-1)).argmax().item())
            src_id, tgt_id = int(pids[src_slot]), int(pids[tgt_slot])
            garrison = int(by_id[src_id][P_SHIPS])
            ships = max(1, min(garrison, int(round(garrison * FRACTIONS[fbin]))))
            if solver is None:
                solver = TargetSolver(obs)
            hit = solver.solve(src_id, tgt_id, ships)
            if hit is not None:
                moves.append([src_id, hit[0], ships])
        return moves


# -----------------------------------------------------------------------------
# Training loop (BC on winning strong-agent seats using frozen StateEncoder)
# -----------------------------------------------------------------------------

def policy_loss(policy, z_local, z_global, batch):
    pmask = batch["pmask"].bool()                                      # (B, 44)
    owned = batch["owned_mask"].bool()                                 # (B, 44)
    launched = batch["launched"].float()                               # (B, 44)
    target_slot = batch["target_slot"].long()                          # (B, 44), -1 if hold/untargeted
    launch_frac = batch["launch_frac"].float()                         # (B, 44)

    out = policy(z_local, z_global, pmask, target_slots=target_slot)
    zero = z_global.sum() * 0.0

    # 1. Launch gate BCE over all owned planets
    if owned.any():
        gate_loss = F.binary_cross_entropy_with_logits(out["gate_logits"][owned], launched[owned])
    else:
        gate_loss = zero

    # 2. Target pointer CE & fraction CE over owned planets that actually hit a real planet
    hit_mask = owned & (target_slot >= 0)                              # (B, 44)
    if hit_mask.any():
        ptr_logits = out["ptr_logits"][hit_mask]                       # (M, 44)
        true_tgt = target_slot[hit_mask]                               # (M,)
        ptr_loss = F.cross_entropy(ptr_logits, true_tgt)
        ptr_acc = (ptr_logits.argmax(dim=-1) == true_tgt).float().mean().item()

        true_bin = fraction_to_bin(launch_frac[hit_mask])              # (M,)
        frac_loss = F.cross_entropy(out["frac_logits"][hit_mask], true_bin)
        frac_acc = (out["frac_logits"][hit_mask].argmax(dim=-1) == true_bin).float().mean().item()
    else:
        ptr_loss = frac_loss = zero
        ptr_acc = frac_acc = 0.0

    total = gate_loss + ptr_loss + 0.5 * frac_loss
    return total, {
        "gate": gate_loss.item(),
        "ptr": ptr_loss.item(),
        "frac": frac_loss.item(),
        "ptr_acc": ptr_acc,
        "frac_acc": frac_acc,
    }


@torch.no_grad()
def evaluate(encoder, policy, batches, device):
    policy.eval()
    sums = {}
    for batch in batches:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        z_local, z_global = encoder(batch)
        _, parts = policy_loss(policy, z_local, z_global, batch)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
    policy.train()
    n = len(batches)
    return {k: v / n for k, v in sums.items()}


def main():
    from functions.dataset import ForecastDataset, collate
    from planner_approach.encoder import load_encoder

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replays", default=str(REPLAYS))
    ap.add_argument("--encoder", default=str(DEFAULT_ENCODER))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-noise", type=float, default=0.05)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_encoder(args.encoder, device=device)
    for p in encoder.parameters():
        p.requires_grad_(False)

    policy = ActionProposer(d=encoder.d).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    n_params = sum(p.numel() for p in policy.parameters())
    print(f"ActionProposer ({n_params:,} params, frozen encoder d={encoder.d}) on {device}", flush=True)

    ds_kwargs = dict(
        include_targets=True,
        winners_only=True,
        allowed_agents=STRONG_AGENTS,
        max_noise=args.max_noise,
    )
    val_ds = ForecastDataset(args.replays, "validation", seed=1, **ds_kwargs)
    val_loader = iter(DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=0))
    val_batches = [next(val_loader) for _ in range(12)]

    train_ds = ForecastDataset(args.replays, "train", seed=0, **ds_kwargs)
    train_loader = iter(
        DataLoader(train_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers, pin_memory=device == "cuda")
    )

    started = time.time()
    for step in range(1, args.steps + 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in next(train_loader).items()}
        with torch.no_grad():
            z_local, z_global = encoder(batch)                         # (B, 44, d), (B, d)

        loss, parts = policy_loss(policy, z_local, z_global, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0:
            rate = 200 * args.batch_size / max(time.time() - started, 1e-6)
            print(
                f"step {step:5d}  loss {loss.item():.4f}  "
                f"(gate {parts['gate']:.3f}  ptr {parts['ptr']:.3f} [{parts['ptr_acc']:.2f}]  "
                f"frac {parts['frac']:.3f} [{parts['frac_acc']:.2f}])  {rate:.0f} samp/s",
                flush=True,
            )
            started = time.time()
        if step % 1000 == 0 or step == args.steps:
            m = evaluate(encoder, policy, val_batches, device)
            print(
                f"step {step:5d}  VAL  gate {m['gate']:.3f}  ptr {m['ptr']:.3f} (acc {m['ptr_acc']:.3f})  "
                f"frac {m['frac']:.3f} (acc {m['frac_acc']:.3f})",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": policy.config, "policy": policy.state_dict(), "step": args.steps}, out_path)
    print(f"saved policy to {out_path}", flush=True)


if __name__ == "__main__":
    main()
