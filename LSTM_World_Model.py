"""Prefrontal Cortex: Self-Referential Multi-Horizon LSTM World Model in 256-dim Space.

Operates strictly inside compressed representation space:
  - `ActionEncoder`: encodes any turn's launch plan (from frozen `z_local (B, 44, 32)`)
    into a compact `64`-dim action intention vector `a_0 (B, 64)`.
  - `SelfRefWorldModel`: 2-layer autoregressive LSTM rolling `z_dream (B, 256)` forward
    across power-of-two horizons `RTL_HORIZONS = (1, 2, 4, 8, 16, 32)`.
    At every step `k = 1..6`, it predicts BOTH:
      1. `z_hat_k (B, 256)` — imagined future `z_dream` at turn `t + h_k`
      2. `a_hat_k (B, 64)`  — predicted *own future action intention* at turn `t + h_k`
    Step `k`'s predicted `(z_hat_k, a_hat_k)` feeds directly into step `k+1` so the
    agent dreams closed-loop continuations of its own future behavior. On the next real
    turn (`t + 1`), step 1's `a_hat_1` can be decoded into a carried-over candidate plan!

Also provides `make_anchor_sample` and `AnchorHorizonDataset` so a single memory anchor
`(game, t, player)` yields all `H` future states AND future actions for both offline
bootstrap training and real-time learning in `realtime.py`.
"""

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.dataset import (
    _eligible_entries,
    _launch_targets,
    _load_game_bundle,
    make_sample,
)
from functions.features import N_SLOTS, global_token, planet_tokens
from functions.nn_utils import mlp
from functions.sim import make_state
from rtl_encoder import D_DREAM, D_GLOBAL, D_LOCAL

# Power-of-two Weber-Fechner horizons: exact 1-turn step + exponential 32-turn reach in 6 steps
RTL_HORIZONS = (1, 2, 4, 8, 16, 32)
D_ACTION = 64
WM_HIDDEN = 256
WM_LAYERS = 2


# -----------------------------------------------------------------------------
# Action Encoder: Variable-length turn plan -> compact (B, d_act) vector
# -----------------------------------------------------------------------------

class ActionEncoder(nn.Module):
    """Permutation-equivariant action encoder from frozen `z_local (B, 44, d_local)` -> `(B, d_act)`."""

    def __init__(self, d_local=D_LOCAL, d_act=D_ACTION):
        super().__init__()
        self.d_local = int(d_local)
        self.d_act = int(d_act)
        self.config = {"d_local": self.d_local, "d_act": self.d_act}

        # Per-launch encoding: [z_src, z_tgt, z_tgt - z_src, frac] -> (3*d_local + 1)
        self.launch_mlp = mlp(3 * self.d_local + 1, 2 * self.d_act, self.d_act)
        # Pooled turn summary: [sum_u, max_u, log1p(n_launches)] -> (2*d_act + 1)
        self.out_mlp = mlp(2 * self.d_act + 1, 2 * self.d_act, self.d_act)
        self.hold_embed = nn.Parameter(0.02 * torch.randn(self.d_act))
        self.norm = nn.LayerNorm(self.d_act)

    def forward(self, z_local, act_mask, target_slot, launch_frac):
        """Vectorized batch encoding (one target per launching slot, used during replay training).

        Args:
            z_local:     (B, 44, d_local) frozen per-planet embeddings
            act_mask:    (B, 44) bool     True where slot launches
            target_slot: (B, 44) int64    target slot in 0..43 (or -1)
            launch_frac: (B, 44) float32  fraction in [0, 1]
        Returns:
            a_vec:       (B, d_act) LayerNorm'd action intention vector
        """
        B, N, D = z_local.shape
        valid = act_mask.bool() & (target_slot >= 0) & (target_slot < N)           # (B, 44)
        safe_tgt = target_slot.clamp(min=0, max=N - 1)                             # (B, 44)
        z_tgt = torch.gather(z_local, 1, safe_tgt.unsqueeze(-1).expand(B, N, D))   # (B, 44, d_local)

        pair = torch.cat(
            [z_local, z_tgt, z_tgt - z_local, launch_frac.float().unsqueeze(-1)],
            dim=-1,
        )                                                                          # (B, 44, 3*d_local + 1)
        u = self.launch_mlp(pair)                                                  # (B, 44, d_act)

        m = valid.unsqueeze(-1).to(u.dtype)                                        # (B, 44, 1)
        n_launches = m.sum(dim=1)                                                  # (B, 1)
        any_launch = n_launches > 0.5                                              # (B, 1) bool

        sum_u = (u * m).sum(dim=1)                                                 # (B, d_act)
        max_u = u.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values        # (B, d_act)
        max_u = torch.where(any_launch, max_u, torch.zeros_like(max_u))            # (B, d_act)

        pooled = self.out_mlp(torch.cat([sum_u, max_u, torch.log1p(n_launches)], dim=-1))  # (B, d_act)
        hold = self.hold_embed.unsqueeze(0).expand(B, -1)                          # (B, d_act)
        return self.norm(torch.where(any_launch, pooled, hold))                    # (B, d_act)

    def encode_plans(self, z_local_single, plans):
        """Encode K variable-length candidate plans for a SINGLE board state `z_local_single (1, 44, d_local)`.

        Supports multi-launch split-expansion plans (where one `src_slot` sends fleets
        to multiple targets on the same turn) in a single batched GPU pass.

        Args:
            z_local_single: (1, 44, d_local) or (44, d_local)
            plans:          list of K plans, each `[(src_slot, tgt_slot, frac), ...]`
        Returns:
            a_vecs:         (K, d_act) LayerNorm'd action vectors
        """
        zl = z_local_single[0] if z_local_single.ndim == 3 else z_local_single     # (44, d_local)
        device = zl.device
        K = len(plans)
        max_orders = max((len(p) for p in plans), default=0)
        if max_orders == 0:
            return self.norm(self.hold_embed.unsqueeze(0).expand(K, -1))           # (K, d_act)

        src_idx = torch.zeros(K, max_orders, dtype=torch.long, device=device)      # (K, L)
        tgt_idx = torch.zeros(K, max_orders, dtype=torch.long, device=device)      # (K, L)
        fracs = torch.zeros(K, max_orders, dtype=torch.float32, device=device)     # (K, L)
        valid = torch.zeros(K, max_orders, dtype=torch.bool, device=device)        # (K, L)

        for k, plan in enumerate(plans):
            for j, (s, t, f) in enumerate(plan):
                if 0 <= s < N_SLOTS and 0 <= t < N_SLOTS and s != t and f > 0.0:
                    src_idx[k, j] = int(s)
                    tgt_idx[k, j] = int(t)
                    fracs[k, j] = min(1.0, float(f))
                    valid[k, j] = True

        z_src = zl[src_idx]                                                        # (K, L, d_local)
        z_tgt = zl[tgt_idx]                                                        # (K, L, d_local)
        pair = torch.cat([z_src, z_tgt, z_tgt - z_src, fracs.unsqueeze(-1)], dim=-1)  # (K, L, 3*d_local + 1)
        u = self.launch_mlp(pair)                                                  # (K, L, d_act)

        m = valid.unsqueeze(-1).to(u.dtype)                                        # (K, L, 1)
        n_launches = m.sum(dim=1)                                                  # (K, 1)
        any_launch = n_launches > 0.5                                              # (K, 1)

        sum_u = (u * m).sum(dim=1)                                                 # (K, d_act)
        max_u = u.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values        # (K, d_act)
        max_u = torch.where(any_launch, max_u, torch.zeros_like(max_u))            # (K, d_act)

        pooled = self.out_mlp(torch.cat([sum_u, max_u, torch.log1p(n_launches)], dim=-1))  # (K, d_act)
        hold = self.hold_embed.unsqueeze(0).expand(K, -1)                          # (K, d_act)
        return self.norm(torch.where(any_launch, pooled, hold))                    # (K, d_act)


# -----------------------------------------------------------------------------
# Self-Referential Multi-Horizon LSTM World Model
# -----------------------------------------------------------------------------

class SelfRefWorldModel(nn.Module):
    """Autoregressive 2-layer LSTM dreaming `(z_hat_k, a_hat_k)` across power-of-two horizons.

    Keeps the `[frozen z_global (d_global) | plastic slots (d_dream - d_global)]`
    LayerNorm geometry consistent at every imagined step so `z_hat_k` stays directly
    comparable to real `z_dream` embeddings (for `PowerCritic`, `ConfidenceCritic`,
    and `DreamDecoder` visualization!).
    """

    def __init__(
        self,
        d_dream=D_DREAM,
        d_global=D_GLOBAL,
        d_act=D_ACTION,
        hidden=WM_HIDDEN,
        n_layers=WM_LAYERS,
        horizons=RTL_HORIZONS,
    ):
        super().__init__()
        self.d_dream = int(d_dream)
        self.d_global = int(d_global)
        self.d_plastic = self.d_dream - self.d_global
        self.d_act = int(d_act)
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.horizons = tuple(int(h) for h in horizons)
        self.config = {
            "d_dream": self.d_dream,
            "d_global": self.d_global,
            "d_act": self.d_act,
            "hidden": self.hidden,
            "n_layers": self.n_layers,
            "horizons": list(self.horizons),
        }

        # Step-size metadata: dt_k = h_k - h_{k-1} (with h_0 = 0)
        prev_h = (0,) + self.horizons[:-1]
        dts = [h - p for h, p in zip(self.horizons, prev_h)]
        self.register_buffer("log_dts", torch.tensor([math.log2(max(dt, 1)) / 5.0 for dt in dts], dtype=torch.float32))
        self.step_embed = nn.Embedding(len(self.horizons), 16)

        self.in_proj = nn.Sequential(
            nn.Linear(self.d_dream + self.d_act + 17, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=self.hidden,
            hidden_size=self.hidden,
            num_layers=self.n_layers,
            batch_first=True,
        )

        # Residual state transition head + manifold norms matching MemoryCompressor output
        self.z_delta_head = mlp(self.hidden, self.hidden, self.d_dream)
        self.glob_norm = nn.LayerNorm(self.d_global)
        self.plastic_norm = nn.LayerNorm(self.d_plastic)

        # Self-referential next-action intention head
        self.a_next_head = nn.Sequential(
            mlp(self.hidden, self.hidden // 2, self.d_act),
            nn.LayerNorm(self.d_act),
        )

    def _normalize_z(self, z):
        """Preserve the exact two-block LayerNorm structure of `z_dream = [z_global | z_plastic]`."""
        zg = self.glob_norm(z[:, : self.d_global])                                 # (B, d_global)
        zp = self.plastic_norm(z[:, self.d_global :])                              # (B, d_plastic)
        return torch.cat([zg, zp], dim=-1)                                         # (B, d_dream)

    def forward(self, z_dream_0, a_0, init_hidden=None):
        """Autoregressively dream H future states and self-actions starting from `(z_dream_0, a_0)`.

        Args:
            z_dream_0:   (B, d_dream) current compressed board representation
            a_0:         (B, d_act)   current candidate action vector
            init_hidden: optional `(h_0, c_0)` LSTM state (None starts fresh from zero)
        Returns:
            dict:
              z_hats: (B, H, d_dream)     predicted future states at `self.horizons`
              a_hats: (B, H, d_act)       predicted self-actions at `self.horizons`
              z_seq:  (B, H + 1, d_dream) full trajectory `[z_dream_0, z_hat_1..z_hat_H]`
              a_seq:  (B, H + 1, d_act)   full action trajectory `[a_0, a_hat_1..a_hat_H]`
        """
        B = z_dream_0.size(0)
        device = z_dream_0.device
        z_curr = z_dream_0                                                         # (B, d_dream)
        a_curr = a_0                                                               # (B, d_act)
        hc = init_hidden

        z_hats, a_hats = [], []
        for k in range(len(self.horizons)):
            step_idx = torch.full((B,), k, dtype=torch.long, device=device)        # (B,)
            s_emb = self.step_embed(step_idx)                                      # (B, 16)
            dt_feat = self.log_dts[k].view(1, 1).expand(B, 1)                      # (B, 1)

            x_k = self.in_proj(torch.cat([z_curr, a_curr, s_emb, dt_feat], dim=-1)).unsqueeze(1)  # (B, 1, H_dim)
            out_k, hc = self.lstm(x_k, hc)                                         # (B, 1, H_dim)
            h_k = out_k[:, 0]                                                      # (B, H_dim)

            z_next = self._normalize_z(z_curr + self.z_delta_head(h_k))            # (B, d_dream)
            a_next = self.a_next_head(h_k)                                         # (B, d_act)

            z_hats.append(z_next)
            a_hats.append(a_next)
            # Feed own imagined state AND own predicted next action into the next step!
            z_curr = z_next
            a_curr = a_next

        z_hats_t = torch.stack(z_hats, dim=1)                                      # (B, H, d_dream)
        a_hats_t = torch.stack(a_hats, dim=1)                                      # (B, H, d_act)
        z_seq = torch.cat([z_dream_0.unsqueeze(1), z_hats_t], dim=1)               # (B, H + 1, d_dream)
        a_seq = torch.cat([a_0.unsqueeze(1), a_hats_t], dim=1)                     # (B, H + 1, d_act)
        return {"z_hats": z_hats_t, "a_hats": a_hats_t, "z_seq": z_seq, "a_seq": a_seq}


def world_model_loss(pred, z_dream_0, z_dream_true, a_true, valid_mask, power_critic=None):
    """Multi-horizon state + delta-direction + self-action prediction loss.

    Args:
        pred:          dict returned by `SelfRefWorldModel.forward`
        z_dream_0:     (B, d_dream) current state
        z_dream_true:  (B, H, d_dream) target future states (typically detached when training WM alone)
        a_true:        (B, H, d_act)   target future actions taken at `t + h_k`
        valid_mask:    (B, H) bool     True where `t + h_k < T` (game still alive)
        power_critic:  optional frozen `PowerCritic` for trajectory value alignment
    Returns:
        `(total_loss, metrics_dict)`
    """
    z_hats = pred["z_hats"].float()                                                # (B, H, d_dream)
    a_hats = pred["a_hats"].float()                                                # (B, H, d_act)
    z_true = z_dream_true.float()                                                  # (B, H, d_dream)
    a_tgt = a_true.float()                                                         # (B, H, d_act)
    B, H, D = z_hats.shape

    # Slightly emphasize near horizons (1, 2, 4) where step-1 accuracy & action continuity are sharpest
    h_w = torch.linspace(1.3, 0.7, H, device=z_hats.device).view(1, H)             # (1, H)
    w = valid_mask.float() * h_w                                                   # (B, H)
    w_sum = w.sum().clamp(min=1.0)

    # 1. Per-horizon latent state MSE
    step_mse = (z_hats - z_true).pow(2).mean(dim=-1)                               # (B, H)
    mse_loss = (step_mse * w).sum() / w_sum

    # 2. Delta direction cosine loss (anti-shortcut: prevents copying z_dream_0)
    d_pred = z_hats - z_dream_0.float().unsqueeze(1)                               # (B, H, d_dream)
    d_true = z_true - z_dream_0.float().unsqueeze(1)                               # (B, H, d_dream)
    cos_z = F.cosine_similarity(d_pred, d_true, dim=-1, eps=1e-6)                  # (B, H)
    delta_loss = ((1.0 - cos_z) * w).sum() / w_sum

    # 3. Self-referential future action intention loss (MSE + cosine)
    act_mse = (a_hats - a_tgt).pow(2).mean(dim=-1)                                 # (B, H)
    act_cos = 1.0 - F.cosine_similarity(a_hats, a_tgt, dim=-1, eps=1e-6)           # (B, H)
    act_loss = ((act_mse + 0.5 * act_cos) * w).sum() / w_sum

    # 4. Optional frozen PowerCritic alignment so imagined futures preserve strategic value
    val_loss = z_hats.sum() * 0.0
    if power_critic is not None:
        true_seq = torch.cat([z_dream_0.unsqueeze(1), z_dream_true], dim=1)        # (B, H + 1, d_dream)
        seq_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=z_hats.device), valid_mask.bool()], dim=1)
        pred_pow = power_critic(pred["z_seq"], valid_mask=seq_mask)["power"]       # (B,)
        with torch.no_grad():
            true_pow = power_critic(true_seq, valid_mask=seq_mask)["power"]        # (B,)
        val_loss = F.mse_loss(pred_pow.float(), true_pow.float())

    total = mse_loss + 0.35 * delta_loss + 0.50 * act_loss + 0.40 * val_loss
    return total, {
        "wm_mse": mse_loss.item(),
        "wm_delta": delta_loss.item(),
        "wm_act": act_loss.item(),
        "wm_val": val_loss.item(),
        "h1_mse": step_mse[:, 0].mean().item(),
        "h_last_mse": step_mse[:, -1].mean().item(),
    }


# -----------------------------------------------------------------------------
# Anchor-Based Multi-Horizon Sample Builder (shared by offline training & realtime.py)
# -----------------------------------------------------------------------------

def make_anchor_sample(game, fc, targets, t, player, horizons=RTL_HORIZONS):
    """Build ONE multi-horizon training sample from a single memory anchor `(game, t, player)`.

    Packs turn `t` (state + action + outcome) AND all `H` future states & actions at
    `t + h_k` for `h_k in horizons` — so retrieving ONE anchor pointer `(game_file, t, player)`
    yields an entire supervised trajectory for World Model, Dual Critics, and Proposer!
    """
    T = len(game)
    t = min(max(int(t), 0), max(T - 2, 0))
    sample = make_sample(game, fc, t, player, action_targets=targets)
    tgt_arr = targets["target_planet"] if targets is not None else None

    fut_p, fut_m, fut_g, fut_valid = [], [], [], []
    fut_owned, fut_launched, fut_frac, fut_tgt = [], [], [], []
    for h in horizons:
        t_k = min(t + h, T - 1)
        state_k = make_state(game, t_k)
        p_k, m_k, pids_k = planet_tokens(game, fc, t_k, player, state=state_k)
        g_k = global_token(game, fc, t_k, player)
        own_k, lau_k, frc_k, tgt_k = _launch_targets(game, t_k, player, pids_k, state_k["planets"], tgt_arr)

        fut_p.append(p_k)
        fut_m.append(m_k)
        fut_g.append(g_k)
        fut_valid.append(t + h < T)
        fut_owned.append(own_k)
        fut_launched.append(lau_k)
        fut_frac.append(frc_k)
        fut_tgt.append(tgt_k)

    sample["fut_planets"] = np.stack(fut_p, axis=0)                                # (H, 44, 146) float32
    sample["fut_pmask"] = np.stack(fut_m, axis=0)                                  # (H, 44) bool
    sample["fut_global"] = np.stack(fut_g, axis=0)                                 # (H, 20) float32
    sample["fut_valid"] = np.array(fut_valid, dtype=bool)                          # (H,) bool
    sample["fut_owned_mask"] = np.stack(fut_owned, axis=0)                         # (H, 44) bool
    sample["fut_launched"] = np.stack(fut_launched, axis=0)                        # (H, 44) float32
    sample["fut_launch_frac"] = np.stack(fut_frac, axis=0)                         # (H, 44) float32
    sample["fut_target_slot"] = np.stack(fut_tgt, axis=0)                          # (H, 44) int64
    sample["turns_left"] = np.float32(max(0, (T - 1) - t))                         # () turns until game end
    return sample


class AnchorHorizonDataset(IterableDataset):
    """Streams `make_anchor_sample` trajectories across `replay_memory/` for offline bootstrap."""

    def __init__(
        self,
        replay_root,
        split="train",
        horizons=RTL_HORIZONS,
        pool_size=24,
        samples_per_game=128,
        seed=0,
        winners_only=False,
        allowed_agents=None,
        max_noise=None,
    ):
        self.root = Path(replay_root)
        self.entries = _eligible_entries(
            self.root,
            split,
            include_targets=True,
            winners_only=winners_only,
            allowed_agents=allowed_agents,
            max_noise=max_noise,
        )
        if not self.entries:
            raise ValueError(f"no eligible {split} games with forecasts & action targets under {self.root}")
        self.horizons = tuple(int(h) for h in horizons)
        self.pool_size = min(pool_size, len(self.entries))
        self.samples_per_game = samples_per_game
        self.seed = seed

    def __iter__(self):
        worker = get_worker_info()
        worker_id, n_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = random.Random(f"rtl-anchor-{self.seed}-{worker_id}")
        entries = self.entries[worker_id::n_workers] or self.entries

        def draw_entry():
            game_file, players = rng.choice(entries)
            game, fc, targets = _load_game_bundle(self.root, game_file, include_targets=True)
            return [game, fc, targets, players, rng.randint(1, self.samples_per_game)]

        pool = [draw_entry() for _ in range(self.pool_size)]
        while True:
            slot = pool[rng.randrange(len(pool))]
            game, fc, targets, players, _ = slot
            T = len(game)
            if T < 2:
                slot[:] = draw_entry()
                continue
            t = rng.randrange(T - 1)
            player = rng.choice(players)
            yield make_anchor_sample(game, fc, targets, t, player, horizons=self.horizons)

            slot[4] -= 1
            if slot[4] == 0:
                slot[:] = draw_entry()
                slot[4] = self.samples_per_game
