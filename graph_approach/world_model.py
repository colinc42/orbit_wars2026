"""Prefrontal Cortex: Action-Conditioned Latent World Model (Imagination).

Operates strictly in representation space `(z_local (B, 44, d), z_global (B, d))`
from `LGNV1GraphEncoder` (never reads raw game features).

Given a current latent state and a turn's variable-length action plan
`(launched, target_slot, launch_frac)`:
  1. `ActionEncoder` encodes each launch `(src i -> tgt j, frac)` as an outgoing
     latent message on `src i`, a scatter-added incoming latent message on
     `tgt j`, and a pooled global action commitment `a_global`.
  2. Recurrent dynamics update a global LSTM `(h_g, c_g)` and per-planet GRU
     `h_p` followed by a lightweight latent cross-planet interaction block.
  3. Residual delta heads predict `(z_local_next, z_global_next)` plus an
     auxiliary `future_share` grounding prediction.

Supports:
  - Autoregressive multi-step rollouts during training (`world_model_loss`)
    with delta supervision and 3x weighting on action-touched planets to prevent
    identity-shortcut and mean collapse.
  - Parallel K-candidate imagination (`imagine`) during live lookahead planning.
"""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from functions.features import N_SLOTS
from functions.nn_utils import mlp
from graph_approach.graph_encoder import D_MODEL, N_HEADS, GraphBlock


def plans_to_action_tensors(plans, n_slots=N_SLOTS, device="cpu"):
    """Convert K candidate plans `[[(src, tgt, frac), ...], ...]` into batched action tensors.

    Returns dict:
        launched    (K, 44) float32  1.0 where slot launches
        target_slot (K, 44) int64    target slot index in 0..43, else -1
        launch_frac (K, 44) float32  fleet fraction in [0, 1]
    """
    K = len(plans)
    launched = torch.zeros(K, n_slots, dtype=torch.float32, device=device)         # (K, 44)
    target_slot = torch.full((K, n_slots), -1, dtype=torch.long, device=device)    # (K, 44)
    launch_frac = torch.zeros(K, n_slots, dtype=torch.float32, device=device)      # (K, 44)

    for b, plan in enumerate(plans):
        for src, tgt, frac in plan:
            if 0 <= src < n_slots and 0 <= tgt < n_slots and src != tgt and frac > 0.0:
                if float(frac) > launch_frac[b, src].item():
                    launched[b, src] = 1.0
                    target_slot[b, src] = int(tgt)
                    launch_frac[b, src] = min(1.0, float(frac))

    return {"launched": launched, "target_slot": target_slot, "launch_frac": launch_frac}


def empty_action_tensors(batch_size, n_slots=N_SLOTS, device="cpu"):
    """Return a "hold all" action dict for `batch_size` parallel dreams."""
    return {
        "launched": torch.zeros(batch_size, n_slots, dtype=torch.float32, device=device),
        "target_slot": torch.full((batch_size, n_slots), -1, dtype=torch.long, device=device),
        "launch_frac": torch.zeros(batch_size, n_slots, dtype=torch.float32, device=device),
    }


class ActionEncoder(nn.Module):
    """Permutation-equivariant latent action encoder: `(z_local, action) -> (a_local, a_global)`."""

    def __init__(self, d=D_MODEL):
        super().__init__()
        self.send_mlp = mlp(2 * d + 1, d, d)
        self.recv_proj = nn.Linear(d, d)
        self.global_act_mlp = mlp(d + 2, d, d)

    def forward(self, z_local, pmask, launched, target_slot, launch_frac):
        """Encode variable-length launches purely in latent space.

        Args:
            z_local:     (B, 44, d)
            pmask:       (B, 44) bool
            launched:    (B, 44) float32 in {0, 1}
            target_slot: (B, 44) int64   target slot in 0..43 or -1
            launch_frac: (B, 44) float32 in [0, 1]

        Returns:
            a_local:  (B, 44, d) per-planet outgoing + incoming action delta
            a_global: (B, d)     whole-turn action commitment summary
        """
        B, N, D = z_local.shape
        dtype = z_local.dtype
        pm = pmask.bool()                                                          # (B, 44)
        valid_tgt = (target_slot >= 0) & (target_slot < N)                         # (B, 44)
        tgt_idx = target_slot.clamp(0, N - 1)                                      # (B, 44)
        tgt_real = torch.gather(pm, 1, tgt_idx)                                    # (B, 44)
        active = (launched > 0.5) & valid_tgt & pm & tgt_real                      # (B, 44)
        act_f = active.unsqueeze(-1).to(dtype)                                     # (B, 44, 1)

        z_tgt = torch.gather(z_local, 1, tgt_idx.unsqueeze(-1).expand(B, N, D))    # (B, 44, d)
        frac_in = (launch_frac.to(dtype) * active.to(dtype)).unsqueeze(-1)         # (B, 44, 1)

        msg = self.send_mlp(torch.cat([z_local, z_tgt, frac_in], dim=-1)) * act_f  # (B, 44, d)
        recv_msg = self.recv_proj(msg) * act_f                                     # (B, 44, d)

        act_in = torch.zeros_like(recv_msg)                                        # (B, 44, d)
        act_in.scatter_add_(1, tgt_idx.unsqueeze(-1).expand(B, N, D), recv_msg)    # (B, 44, d)
        m = pm.unsqueeze(-1).to(dtype)                                             # (B, 44, 1)
        a_local = (msg + act_in) * m                                               # (B, 44, d)

        n_real = pm.sum(dim=1, keepdim=True).clamp(min=1.0).to(dtype)              # (B, 1)
        n_act = active.sum(dim=1, keepdim=True).to(dtype)                          # (B, 1)
        launch_rate = n_act / n_real                                               # (B, 1)
        mean_frac = (launch_frac.to(dtype) * active.to(dtype)).sum(dim=1, keepdim=True) / n_act.clamp(min=1.0)
        msg_mean = msg.sum(dim=1) / n_real                                         # (B, d)
        a_global = self.global_act_mlp(torch.cat([msg_mean, launch_rate, mean_frac], dim=-1))
        return a_local, a_global


class LatentWorldModel(nn.Module):
    """Action-conditioned recurrent latent world model (LSTM global + GRU per-planet)."""

    def __init__(self, d=D_MODEL, n_heads=N_HEADS):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.config = {"d": d, "n_heads": n_heads}

        self.action_encoder = ActionEncoder(d)

        # Initialize recurrent states from the starting latent state
        self.init_hg = nn.Linear(d, d)
        self.init_cg = nn.Linear(d, d)
        self.init_hp = nn.Linear(d, d)

        # Recurrent dynamics cells
        self.global_lstm = nn.LSTMCell(2 * d, d)
        self.local_gru = nn.GRUCell(2 * d, d)

        # Latent cross-planet interaction so imagined actions propagate across the board
        self.g_to_p = nn.Linear(d, d)
        self.interact = GraphBlock(d, n_heads)

        # Residual delta readouts + auxiliary tactical share grounding
        self.local_delta = mlp(d, d, d)
        self.global_delta = mlp(2 * d, d, d)
        self.global_norm = nn.LayerNorm(d)
        self.share_head = nn.Linear(d, 1)

    def init_state(self, z_local, z_global, pmask):
        """Initialize recurrent world-model memory `(h_g, c_g, h_p)` from starting latent state."""
        m = pmask.unsqueeze(-1).to(z_local.dtype)                                  # (B, 44, 1)
        h_g = torch.tanh(self.init_hg(z_global))                                   # (B, d)
        c_g = torch.tanh(self.init_cg(z_global))                                   # (B, d)
        h_p = torch.tanh(self.init_hp(z_local)) * m                                # (B, 44, d)
        return (h_g, c_g, h_p)

    def step(self, z_local, z_global, pmask, action, state=None):
        """Advance one imagined turn in latent space.

        Args:
            z_local:  (B, 44, d)
            z_global: (B, d)
            pmask:    (B, 44) bool
            action:   dict with `launched (B, 44)`, `target_slot (B, 44)`, `launch_frac (B, 44)`
            state:    optional `(h_g, c_g, h_p)` from previous imagined step

        Returns:
            z_local_next:  (B, 44, d)
            z_global_next: (B, d)
            next_state:    (h_g, c_g, h_p)
            share_pred:    (B,) predicted ship share in [0, 1]
        """
        B, N, D = z_local.shape
        dtype = z_local.dtype
        pm = pmask.bool()                                                          # (B, 44)
        m = pm.unsqueeze(-1).to(dtype)                                             # (B, 44, 1)

        if state is None:
            h_g, c_g, h_p = self.init_state(z_local, z_global, pm)
        else:
            h_g, c_g, h_p = state

        a_local, a_global = self.action_encoder(
            z_local, pm, action["launched"], action["target_slot"], action["launch_frac"]
        )                                                                          # (B, 44, d), (B, d)

        # 1. Global LSTM update
        h_g, c_g = self.global_lstm(torch.cat([z_global, a_global], dim=-1), (h_g, c_g))

        # 2. Per-planet GRU update (batched over B * 44 slots)
        p_in = torch.cat([z_local, a_local], dim=-1).reshape(B * N, 2 * D)         # (B*44, 2*d)
        h_p = self.local_gru(p_in, h_p.reshape(B * N, D)).view(B, N, D) * m        # (B, 44, d)

        # 3. Cross-planet latent interaction (masked so padded slots never leak; self-loop prevents NaN)
        eye = torch.eye(N, dtype=torch.bool, device=z_local.device).unsqueeze(0)   # (1, 44, 44)
        valid_key = pm.unsqueeze(1).expand(B, N, N) | eye                          # (B, 44, 44)
        attn_bias = torch.zeros(B, 1, N, N, device=z_local.device, dtype=dtype)
        attn_bias = attn_bias.masked_fill(~valid_key.unsqueeze(1), float("-inf"))  # (B, 1, 44, 44)

        h_ctx = (h_p + self.g_to_p(h_g).unsqueeze(1)) * m                          # (B, 44, d)
        h_ctx = self.interact(h_ctx, attn_bias) * m                                # (B, 44, d)

        # 4. Residual latent transition
        z_local_next = (z_local + self.local_delta(h_ctx)) * m                     # (B, 44, d)
        h_p_mean = h_ctx.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)                  # (B, d)
        z_global_next = self.global_norm(z_global + self.global_delta(torch.cat([h_g, h_p_mean], dim=-1)))
        share_pred = torch.sigmoid(self.share_head(h_g).squeeze(-1))               # (B,)

        return z_local_next, z_global_next, (h_g, c_g, h_ctx), share_pred

    @torch.no_grad()
    def imagine(
        self,
        z_local,
        z_global,
        pmask,
        plans,
        horizon=3,
        continuation_policy=None,
        owned_mask=None,
        gate_threshold=0.25,
    ):
        """Roll out K candidate plans in parallel for `horizon` steps in latent space.

        Args:
            z_local:  (1, 44, d) current latent planet states
            z_global: (1, d)     current global latent state
            pmask:    (1, 44) bool
            plans:    list of K candidate plans `[[(src, tgt, frac), ...], ...]`
            horizon:  number of imagined steps (>= 1)
            continuation_policy: optional `ActionProposer` used to roll greedy follow-up
                                 actions on steps 2..horizon (if None, coasts with hold-all).
            owned_mask: optional `(1, 44)` bool (required only if `continuation_policy` is set).

        Returns:
            z_globals_traj: (K, horizon, d)
            z_locals_traj:  (K, horizon, 44, d)
        """
        K = len(plans)
        device = z_local.device
        N = z_local.size(1)

        zl = z_local.expand(K, -1, -1).clone()                                     # (K, 44, d)
        zg = z_global.expand(K, -1).clone()                                        # (K, d)
        pm = pmask.expand(K, -1)                                                   # (K, 44)
        owned_k = owned_mask.expand(K, -1) if owned_mask is not None else None     # (K, 44)

        state = self.init_state(zl, zg, pm)
        first_action = plans_to_action_tensors(plans, n_slots=N, device=device)
        hold_action = empty_action_tensors(K, n_slots=N, device=device)

        zg_steps, zl_steps = [], []
        for step_idx in range(horizon):
            if step_idx == 0:
                act = first_action
            elif continuation_policy is not None and owned_k is not None:
                from policy import FRACTIONS

                out = continuation_policy(zl, zg, pm)
                gate_p = torch.sigmoid(out["gate_logits"])                         # (K, 44)
                fire = (gate_p >= gate_threshold) & owned_k                        # (K, 44)
                tgt = out["ptr_logits"].argmax(dim=-1)                             # (K, 44)
                bins = torch.tensor(FRACTIONS, device=device, dtype=zl.dtype)
                frac = bins[out["frac_logits"].argmax(dim=-1)] * fire.to(zl.dtype) # (K, 44)
                act = {
                    "launched": fire.to(torch.float32),
                    "target_slot": torch.where(fire, tgt, torch.full_like(tgt, -1)),
                    "launch_frac": frac.to(torch.float32),
                }
            else:
                act = hold_action

            zl, zg, state, _ = self.step(zl, zg, pm, act, state=state)
            zg_steps.append(zg)
            zl_steps.append(zl)

        return torch.stack(zg_steps, dim=1), torch.stack(zl_steps, dim=1)


# -----------------------------------------------------------------------------
# Multi-horizon autoregressive training loss (anti-shortcut, anti-collapse)
# -----------------------------------------------------------------------------

def world_model_loss(world_model, z_locals_true, z_globals_true, seq_batch, warmup_steps=1):
    """Autoregressive multi-step latent dynamics loss over a trajectory window.

    Args:
        z_locals_true:  (B, W, 44, d) frozen encoder outputs across consecutive turns
        z_globals_true: (B, W, d)
        seq_batch:      window batch dict (`pmask`, `pids`, `launched`, `target_slot`,
                        `launch_frac`, `future_share`)
        warmup_steps:   number of initial turns used to warm up `LGNV1GraphEncoder`
                        (rollout begins at index `t0 = warmup_steps - 1`).
    """
    B, W, N, D = z_locals_true.shape
    t0 = max(0, int(warmup_steps) - 1)
    horizon = W - 1 - t0
    if horizon < 1:
        raise ValueError(f"window={W} must be > warmup_steps={warmup_steps} for world-model rollouts")

    pmask_all = seq_batch["pmask"].bool()                                          # (B, W, 44)
    pids_all = seq_batch.get("pids")
    launched_all = seq_batch["launched"].float()                                   # (B, W, 44)
    target_all = seq_batch["target_slot"].long()                                   # (B, W, 44)
    frac_all = seq_batch["launch_frac"].float()                                    # (B, W, 44)
    share_all = seq_batch["future_share"].float()                                  # (B, W)

    zl = z_locals_true[:, t0]                                                      # (B, 44, d)
    zg = z_globals_true[:, t0]                                                     # (B, d)
    pm0 = pmask_all[:, t0]                                                         # (B, 44)
    state = world_model.init_state(zl, zg, pm0)

    g_losses, g_delta_losses, l_losses, s_losses = [], [], [], []
    cos_vals = []

    for k in range(horizon):
        t_cur = t0 + k
        t_nxt = t_cur + 1
        pm_cur = pmask_all[:, t_cur]                                               # (B, 44)
        pm_nxt = pmask_all[:, t_nxt]                                               # (B, 44)

        action = {
            "launched": launched_all[:, t_cur],
            "target_slot": target_all[:, t_cur],
            "launch_frac": frac_all[:, t_cur],
        }
        zl_hat, zg_hat, state, share_pred = world_model.step(zl, zg, pm_cur, action, state=state)

        zg_true = z_globals_true[:, t_nxt]                                         # (B, d)
        zg_prev_true = z_globals_true[:, t_cur]                                    # (B, d)
        zl_true = z_locals_true[:, t_nxt]                                          # (B, 44, d)

        # 1. Global state prediction + cosine alignment + delta supervision
        cos = F.cosine_similarity(zg_hat.float(), zg_true.float(), dim=-1).mean()
        g_loss = F.smooth_l1_loss(zg_hat.float(), zg_true.float()) + 0.5 * (1.0 - cos)
        g_delta = F.smooth_l1_loss((zg_hat - zg_prev_true).float(), (zg_true - zg_prev_true).float())

        # 2. Per-planet latent prediction over persistent planets (3x weight on action-touched slots)
        persist = pm_cur & pm_nxt                                                  # (B, 44)
        if pids_all is not None:
            persist = persist & (pids_all[:, t_cur] == pids_all[:, t_nxt]) & (pids_all[:, t_nxt] >= 0)

        if persist.any():
            # Mark launching source slots and their target slots for higher action-sensitivity weight.
            touched = (action["launched"] > 0.5) & persist                         # (B, 44)
            tgt_valid = touched & (action["target_slot"] >= 0) & (action["target_slot"] < N)
            if tgt_valid.any():
                tgt_hits = torch.zeros(B, N, device=touched.device, dtype=torch.int32)
                tgt_idx = action["target_slot"].clamp(0, N - 1)
                tgt_hits.scatter_add_(1, tgt_idx, tgt_valid.int())
                touched = touched | ((tgt_hits > 0) & persist)

            per_slot = F.smooth_l1_loss(zl_hat.float(), zl_true.float(), reduction="none").mean(dim=-1)  # (B, 44)
            weights = torch.where(touched, torch.full_like(per_slot, 3.0), torch.ones_like(per_slot))
            w_mask = weights * persist.float()
            l_loss = (per_slot * w_mask).sum() / w_mask.sum().clamp(min=1.0)
        else:
            l_loss = zg_hat.sum() * 0.0

        # 3. Auxiliary tactical ship-share grounding
        s_loss = F.mse_loss(share_pred.float(), share_all[:, t_nxt])

        g_losses.append(g_loss)
        g_delta_losses.append(g_delta)
        l_losses.append(l_loss)
        s_losses.append(s_loss)
        cos_vals.append(cos.item())

        # Autoregressive roll forward: carry our own imagined latent state to next step
        zl, zg = zl_hat, zg_hat

    loss_g = torch.stack(g_losses).mean()
    loss_gd = torch.stack(g_delta_losses).mean()
    loss_l = torch.stack(l_losses).mean()
    loss_s = torch.stack(s_losses).mean()
    total = loss_g + 2.0 * loss_gd + loss_l + 2.0 * loss_s

    return total, {
        "z_glob": loss_g.item(),
        "z_delta": loss_gd.item(),
        "z_loc": loss_l.item(),
        "share": loss_s.item(),
        "cos": sum(cos_vals) / len(cos_vals),
    }


def load_world_model(path, device="cpu"):
    """Load a trained `LatentWorldModel` checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    wm = LatentWorldModel(**ckpt["config"]).to(device)
    wm.load_state_dict(ckpt["world_model"])
    wm.eval()
    return wm
