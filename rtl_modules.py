"""Motor Cortex (`RTLActionProposer`), Sequence Dual Critics (`PowerCritic`,
`ConfidenceCritic`), and Risk-Aware Selection for the RTL Agent.

All modules operate strictly in representation space:
  - `RTLActionProposer`: conditions frozen `z_local (B, 44, 32)` on compressed
    `z_dream (B, 256)` plus an optional `64`-dim carried-over `intent_vec` (from
    last turn's LSTM `a_hat_1`). Proposes diverse plans including HOLD, carried-over
    self-continuations, surgical strikes, coordinated multi-planet focus-fire,
    split expansions, and full-board tactical samples.
  - `PowerCritic`: evaluates the ENTIRE dreamed sequence `[z_0, z_hat_1..z_hat_6]`
    `(B, 7, 256)` via a lightweight 2-layer Transformer -> power balance in `[-1, 1]`.
  - `ConfidenceCritic`: evaluates the full dreamed `(z_seq, a_seq)` sequence ->
    trustworthiness `conf` in `(0, 1)` calibrated directly against memory-anchor
    dream-vs-reality prediction errors!
  - `select_candidate`: replaces raw `argmax` with diminishing-returns log-confidence
    utility `U = power + beta * ln(conf)` + sharp top-p probabilistic selection.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.nn_utils import mlp
from LSTM_World_Model import D_ACTION, RTL_HORIZONS
from policy import FRACTIONS, N_FRACTIONS, fraction_to_bin
from rtl_encoder import D_DREAM, D_LOCAL


# =============================================================================
# 1. Motor Cortex: Intent-Aware Action Proposer + Diverse Candidate Generator
# =============================================================================

class RTLActionProposer(nn.Module):
    """Per-planet Pointer Policy conditioned on `z_dream (B, 256)` + optional `intent_vec (B, 64)`.

    Serves TWO roles cleanly with one set of weights:
      1. Dedicated proposer (`intent_vec=None`): generates fresh candidate plans from `(z_local, z_dream)`.
      2. Self-continuation decoder (`intent_vec=a_hat_1`): decodes the LSTM's predicted
         next-turn action intention back into concrete `(src_slot, tgt_slot, frac)` orders!
    """

    def __init__(self, d_local=D_LOCAL, d_dream=D_DREAM, d_act=D_ACTION, d_hidden=128):
        super().__init__()
        self.d_local = int(d_local)
        self.d_dream = int(d_dream)
        self.d_act = int(d_act)
        self.d_hidden = int(d_hidden)
        self.config = {
            "d_local": self.d_local,
            "d_dream": self.d_dream,
            "d_act": self.d_act,
            "d_hidden": self.d_hidden,
        }

        # Context vector: [z_dream (256), intent_vec (64), has_intent_flag (1)] -> d_hidden
        self.ctx_proj = mlp(self.d_dream + self.d_act + 1, self.d_hidden, self.d_hidden)
        self.slot_proj = nn.Linear(self.d_local, self.d_hidden)
        self.fuse = mlp(2 * self.d_hidden, 2 * self.d_hidden, self.d_hidden)
        self.norm = nn.LayerNorm(self.d_hidden)

        self.gate_head = mlp(self.d_hidden, self.d_hidden // 2, 1)
        self.query = nn.Linear(self.d_hidden, self.d_hidden)
        self.key = nn.Linear(self.d_hidden, self.d_hidden)
        self.frac_head = mlp(2 * self.d_hidden, self.d_hidden, N_FRACTIONS)

    def encode_slots(self, z_local, z_dream, pmask, intent_vec=None, has_intent=None):
        """Fuse per-planet `z_local (B, 44, dl)` with `z_dream (B, 256)` + optional `intent_vec (B, 64)`."""
        B, N, _ = z_local.shape
        device, dtype = z_local.device, z_local.dtype

        if intent_vec is None:
            intent = torch.zeros(B, self.d_act, device=device, dtype=dtype)        # (B, d_act)
            flag = torch.zeros(B, 1, device=device, dtype=dtype)                   # (B, 1)
        else:
            intent = intent_vec.to(device=device, dtype=dtype)                     # (B, d_act)
            if has_intent is None:
                flag = torch.ones(B, 1, device=device, dtype=dtype)                # (B, 1)
            else:
                flag = has_intent.to(device=device, dtype=dtype).view(B, 1)        # (B, 1)
                intent = intent * flag

        ctx = self.ctx_proj(torch.cat([z_dream.to(dtype), intent, flag], dim=-1))  # (B, d_hidden)
        ctx_exp = ctx.unsqueeze(1).expand(B, N, self.d_hidden)                     # (B, 44, d_hidden)
        s = self.slot_proj(z_local)                                                # (B, 44, d_hidden)
        h = self.norm(s + self.fuse(torch.cat([s, ctx_exp], dim=-1)))              # (B, 44, d_hidden)
        return h * pmask.bool().unsqueeze(-1).to(h.dtype)                          # (B, 44, d_hidden)

    def forward(self, z_local, z_dream, pmask, intent_vec=None, has_intent=None, target_slots=None):
        """Predict `(gate_logits, ptr_logits, frac_logits, h)` for every planet slot."""
        B, N, _ = z_local.shape
        h = self.encode_slots(z_local, z_dream, pmask, intent_vec=intent_vec, has_intent=has_intent)
        gate_logits = self.gate_head(h).squeeze(-1)                                # (B, 44)

        q, k = self.query(h), self.key(h)                                          # each (B, 44, d_hidden)
        ptr_logits = torch.einsum("bid,bjd->bij", q, k) / math.sqrt(self.d_hidden) # (B, 44, 44)
        eye = torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)         # (1, 44, 44)
        invalid = (~pmask.bool().unsqueeze(1).expand(B, N, N)) | eye               # (B, 44, 44)
        ptr_logits = ptr_logits.masked_fill(invalid, -1e9)                         # (B, 44, 44)

        tgt_idx = ptr_logits.argmax(dim=-1) if target_slots is None else target_slots.clamp(min=0)
        h_tgt = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(B, N, self.d_hidden))  # (B, 44, d_hidden)
        frac_logits = self.frac_head(torch.cat([h, h_tgt], dim=-1))                # (B, 44, 6)
        return {"gate_logits": gate_logits, "ptr_logits": ptr_logits, "frac_logits": frac_logits, "h": h}

    @torch.no_grad()
    def greedy_plan(self, z_local, z_dream, pmask, owned_idx, gate_thresh=0.22):
        """Deterministic full-board greedy plan: fire every owned planet with `gate_prob >= gate_thresh`."""
        out = self.forward(z_local, z_dream, pmask, intent_vec=None)
        h = out["h"][0]                                                            # (44, d_hidden)
        gate_p = torch.sigmoid(out["gate_logits"][0]).cpu().numpy()                # (44,)
        ptr_best = out["ptr_logits"][0].argmax(dim=-1).cpu().numpy()               # (44,)
        pmask_np = pmask[0].bool().cpu().numpy()                                   # (44,)

        plan = []
        for s in owned_idx:
            if gate_p[s] >= gate_thresh:
                t = int(ptr_best[s])
                if pmask_np[t] and t != s:
                    f_idx = self.frac_head(torch.cat([h[s], h[t]], dim=-1)).argmax().item()
                    plan.append((s, t, FRACTIONS[f_idx]))
        return plan

    @torch.no_grad()
    def decode_intent(self, z_local, z_dream, pmask, owned_idx, intent_vec, gate_thresh=0.25):
        """Decode a single `intent_vec (1, 64)` into a concrete turn plan on the current board."""
        out = self.forward(z_local, z_dream, pmask, intent_vec=intent_vec)
        h = out["h"][0]                                                            # (44, d_hidden)
        gate_p = torch.sigmoid(out["gate_logits"][0]).cpu().numpy()                # (44,)
        ptr_best = out["ptr_logits"][0].argmax(dim=-1).cpu().numpy()               # (44,)
        pmask_np = pmask[0].bool().cpu().numpy()                                   # (44,)

        plan = []
        for s in owned_idx:
            if gate_p[s] >= gate_thresh:
                t = int(ptr_best[s])
                if pmask_np[t] and t != s:
                    f_idx = self.frac_head(torch.cat([h[s], h[t]], dim=-1)).argmax().item()
                    plan.append((s, t, FRACTIONS[f_idx]))
        return plan

    @torch.no_grad()
    def propose_candidates(
        self,
        z_local,
        z_dream,
        pmask,
        owned_idx,
        carried_intents=None,
        extra_candidates=None,
        n_candidates=20,
        temp=0.9,
        rng=None,
    ):
        """Generate up to `n_candidates` diverse, deduplicated plans for a SINGLE state (`B = 1`).

        Candidate menu covers actions the old proposer missed:
          1. HOLD (`[]`)
          2. Carried-over self-continuation plan(s) decoded from last turn's `a_hat_1` (winning + runner-up)
          3. Deterministic greedy full-board plans (all planets with `gate >= 0.18` / `>= 0.28` firing argmax orders)
          4. Surgical 1-planet strikes (top-3 owned planets by launch gate)
          5. Coordinated multi-planet focus-fire strikes (2-4 owned planets converging on top target)
          6. Split-expansion plans (strongest owned planet splitting ships across its top-2 targets)
          7. Diverse stochastic full-board tactical variations (conservative / calibrated / aggressive)
        """
        rng = rng if rng is not None else np.random.default_rng()
        pmask_np = pmask[0].bool().cpu().numpy()                                   # (44,)
        n_real = int(pmask_np.sum())
        if not owned_idx or n_real < 2:
            return [[]]

        out = self.forward(z_local, z_dream, pmask, intent_vec=None)
        h = out["h"][0]                                                            # (44, d_hidden)
        gate_probs = torch.sigmoid(out["gate_logits"][0]).cpu().numpy()            # (44,)
        ptr_logits = out["ptr_logits"][0]                                          # (44, 44)
        ptr_probs = torch.softmax(ptr_logits, dim=-1).cpu().numpy()                # (44, 44)
        ptr_best = ptr_logits.argmax(dim=-1).cpu().numpy()                         # (44,)

        def best_frac(s, t):
            idx = self.frac_head(torch.cat([h[s], h[t]], dim=-1)).argmax().item()
            return FRACTIONS[idx]

        def sample_frac(s, t):
            logits = self.frac_head(torch.cat([h[s], h[t]], dim=-1)) / max(temp, 0.1)
            pr = torch.softmax(logits, dim=-1).cpu().numpy()
            return FRACTIONS[int(rng.choice(N_FRACTIONS, p=pr))]

        candidates = [[]]  # 1. Always evaluate HOLD

        # 2. Carried-over self-continuation plans (from previous turn's chosen + runner-up dreams)
        if carried_intents:
            for intent in carried_intents:
                if intent is None:
                    continue
                iv = intent.unsqueeze(0) if intent.ndim == 1 else intent
                cont_plan = self.decode_intent(z_local, z_dream, pmask, owned_idx, iv)
                if cont_plan:
                    candidates.append(cont_plan)

        # 3. Deterministic greedy full-board plans (clean multi-planet launches with zero sampling noise)
        for thr in (0.10, 0.18, 0.28):
            greedy = []
            for s in owned_idx:
                if gate_probs[s] >= thr:
                    t = int(ptr_best[s])
                    if pmask_np[t] and t != s:
                        greedy.append((s, t, best_frac(s, t)))
            if greedy:
                candidates.append(greedy)

        # 3b. Optional subcortical reflexive opportunity plans (still evaluated purely in latent space!)
        if extra_candidates:
            for plan in extra_candidates:
                if plan:
                    candidates.append(plan)

        # 4. Surgical 1-planet strikes from top-3 gate-probability owned planets
        top_owned = sorted(owned_idx, key=lambda s: gate_probs[s], reverse=True)
        for s in top_owned[:3]:
            t = int(ptr_best[s])
            if pmask_np[t] and t != s:
                candidates.append([(s, t, best_frac(s, t))])

        # 4. Coordinated multi-planet focus-fire swarms (2-4 planets converging on a shared target)
        if len(owned_idx) >= 2:
            # Rank targets by summed gate-weighted pointer mass across all owned planets
            tgt_mass = np.zeros(ptr_probs.shape[1], dtype=np.float32)              # (44,)
            for s in owned_idx:
                tgt_mass += (0.2 + gate_probs[s]) * ptr_probs[s]
            tgt_mass[~pmask_np] = -1.0
            top_targets = np.argsort(tgt_mass)[::-1][:2]
            for tgt in top_targets:
                tgt = int(tgt)
                if not pmask_np[tgt]:
                    continue
                # Pick 2-4 owned planets most inclined to hit `tgt`
                attackers = [s for s in owned_idx if s != tgt]
                attackers.sort(key=lambda s: ptr_probs[s, tgt] * (0.3 + gate_probs[s]), reverse=True)
                swarm = [(s, tgt, max(0.50, best_frac(s, tgt))) for s in attackers[: min(4, len(attackers))]]
                if len(swarm) >= 2:
                    candidates.append(swarm)

        # 5. Split-expansion candidate (top owned planet splits garrison across its top-2 targets)
        if n_real >= 3:
            s0 = top_owned[0]
            top2 = torch.topk(ptr_logits[s0], k=min(2, n_real - 1)).indices.cpu().tolist()
            valid_t = [int(t) for t in top2 if pmask_np[t] and t != s0]
            if len(valid_t) == 2:
                candidates.append([(s0, valid_t[0], 0.45), (s0, valid_t[1], 0.45)])

        # 6. Diverse stochastic full-board tactical samples across aggression scales
        scales = (0.65, 1.0, 1.0, 1.4, 1.8)
        top_k = min(4, max(1, n_real - 1))
        ptr_cache = {}
        max_tries = n_candidates * 3
        tries = 0
        while len(candidates) < n_candidates and tries < max_tries:
            tries += 1
            scale = scales[tries % len(scales)]
            plan = []
            for s in owned_idx:
                p = min(0.95, float(gate_probs[s]) * scale)
                if rng.random() < p:
                    if rng.random() < 0.5:
                        t = int(ptr_best[s])
                    else:
                        if s not in ptr_cache:
                            tv, ti = torch.topk(ptr_logits[s], k=top_k)
                            pr = torch.softmax(tv / max(temp, 0.1), dim=-1).cpu().numpy()
                            ptr_cache[s] = (ti.cpu().numpy(), pr)
                        idxs, pr = ptr_cache[s]
                        t = int(rng.choice(idxs, p=pr))
                    if pmask_np[t] and t != s:
                        frac = best_frac(s, t) if rng.random() < 0.5 else sample_frac(s, t)
                        plan.append((s, t, frac))
            candidates.append(plan)

        # Deduplicate while preserving order
        unique, seen = [], set()
        for plan in candidates:
            key = tuple(sorted((int(s), int(t), round(float(f), 2)) for s, t, f in plan))
            if key not in seen:
                seen.add(key)
                unique.append(plan)
            if len(unique) >= n_candidates:
                break
        return unique


def proposer_loss(proposer, z_local, z_dream, batch, intent_vec=None, intent_dropout=0.5):
    """Behavior-cloning + intent-decoding loss for `RTLActionProposer`.

    When `intent_vec` (e.g. `ActionEncoder` embedding of the true turn action) is passed,
    randomly drops it with probability `intent_dropout` so the SAME network learns both:
      - proposing strong fresh moves (`has_intent=0`), AND
      - decoding a 64-dim self-predicted intention `a_hat_1` back into exact planet orders (`has_intent=1`)!
    """
    B = z_local.size(0)
    pmask = batch["pmask"].bool()                                                  # (B, 44)
    owned = batch["owned_mask"].bool()                                             # (B, 44)
    launched = batch["launched"].float()                                           # (B, 44)
    target_slot = batch["target_slot"].long()                                      # (B, 44)
    launch_frac = batch["launch_frac"].float()                                     # (B, 44)

    has_intent = None
    if intent_vec is not None:
        keep = (torch.rand(B, device=z_local.device) >= intent_dropout).float()    # (B,)
        has_intent = keep

    out = proposer(
        z_local,
        z_dream,
        pmask,
        intent_vec=intent_vec,
        has_intent=has_intent,
        target_slots=target_slot,
    )
    zero = z_dream.sum() * 0.0

    # 1. Launch gate BCE over owned planets
    if owned.any():
        gate_loss = F.binary_cross_entropy_with_logits(out["gate_logits"][owned].float(), launched[owned])
    else:
        gate_loss = zero

    # 2. Target pointer CE & fleet fraction CE over planets with resolved valid launches
    valid_launch = owned & (launched > 0.5) & (target_slot >= 0)                   # (B, 44)
    if valid_launch.any():
        ptr_logits = out["ptr_logits"][valid_launch].float()                       # (L, 44)
        ptr_targets = target_slot[valid_launch]                                    # (L,)
        ptr_loss = F.cross_entropy(ptr_logits, ptr_targets)
        ptr_acc = (ptr_logits.argmax(dim=-1) == ptr_targets).float().mean().item()

        frac_logits = out["frac_logits"][valid_launch].float()                     # (L, 6)
        frac_targets = fraction_to_bin(launch_frac[valid_launch])                  # (L,)
        frac_loss = F.cross_entropy(frac_logits, frac_targets)
        frac_acc = (frac_logits.argmax(dim=-1) == frac_targets).float().mean().item()
    else:
        ptr_loss = frac_loss = zero
        ptr_acc = frac_acc = 0.0

    total = gate_loss + ptr_loss + 0.5 * frac_loss
    return total, {
        "p_gate": gate_loss.item(),
        "p_ptr": ptr_loss.item(),
        "p_frac": frac_loss.item(),
        "ptr_acc": ptr_acc,
        "frac_acc": frac_acc,
    }


# =============================================================================
# 2. Sequence Dual Critics: PowerCritic (Trajectory Value) + ConfidenceCritic
# =============================================================================

class _SeqEncoder(nn.Module):
    """Lightweight 2-layer Transformer over short trajectory sequences `(B, L, d_in)` (L <= 8)."""

    def __init__(self, d_in, d_hidden=128, n_heads=4, n_layers=2, max_len=12):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.pos_embed = nn.Parameter(0.02 * torch.randn(1, max_len, d_hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=d_hidden,
            nhead=n_heads,
            dim_feedforward=2 * d_hidden,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_hidden)
        self.pool_attn = nn.Linear(d_hidden, 1)

    def forward(self, x, valid_mask=None):
        """Encode `x (B, L, d_in)` -> `(tokens (B, L, d_hidden), pooled (B, d_hidden))`."""
        B, L, _ = x.shape
        h = self.in_proj(x) + self.pos_embed[:, :L, :]                             # (B, L, d_hidden)
        key_pad = (~valid_mask.bool()) if valid_mask is not None else None         # (B, L)
        # Never mask step 0 so attention always has at least one valid token
        if key_pad is not None:
            key_pad = key_pad.clone()
            key_pad[:, 0] = False
        h = self.norm(self.encoder(h, src_key_padding_mask=key_pad))               # (B, L, d_hidden)

        scores = self.pool_attn(h).squeeze(-1)                                     # (B, L)
        if key_pad is not None:
            scores = scores.masked_fill(key_pad, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)                            # (B, L, 1)
        pooled = (h * w).sum(dim=1)                                                # (B, d_hidden)
        return h, pooled


class PowerCritic(nn.Module):
    """Sequence Power-Balance Critic: scores an ENTIRE trajectory `[z_0, z_1..z_H] (B, L, 256)`.

    Sees trajectory slope, inflection points, and momentum across all horizons at once,
    outputting whether this path puts the agent on track to win (`power` in `[-1, 1]`).
    """

    def __init__(self, d_dream=D_DREAM, d_hidden=128, n_heads=4, n_layers=2, max_len=len(RTL_HORIZONS) + 2):
        super().__init__()
        self.d_dream = int(d_dream)
        self.config = {
            "d_dream": self.d_dream,
            "d_hidden": int(d_hidden),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "max_len": int(max_len),
        }
        self.seq = _SeqEncoder(self.d_dream, d_hidden=d_hidden, n_heads=n_heads, n_layers=n_layers, max_len=max_len)
        self.win_head = nn.Linear(d_hidden, 1)
        self.power_head = nn.Linear(d_hidden, 1)
        self.share_head = nn.Linear(d_hidden, 1)

    def forward(self, z_seq, valid_mask=None):
        """z_seq: (B, L, d_dream) -> dict: win_logit (B,), power (B,) in [-1,1], share (B,) in [0,1]."""
        _, pooled = self.seq(z_seq, valid_mask=valid_mask)                         # (B, d_hidden)
        return {
            "win_logit": self.win_head(pooled).squeeze(-1),                        # (B,)
            "power": torch.tanh(self.power_head(pooled).squeeze(-1)),              # (B,) in [-1, 1]
            "share": torch.sigmoid(self.share_head(pooled).squeeze(-1)),           # (B,) in [0, 1]
        }

    def score(self, z_seq, valid_mask=None):
        """Balanced trajectory score: power + win probability + 15% 50-turn ship-share tie-breaker."""
        out = self.forward(z_seq, valid_mask=valid_mask)
        win_signed = 2.0 * torch.sigmoid(out["win_logit"]) - 1.0                   # (B,) in [-1, 1]
        share_signed = 2.0 * out["share"] - 1.0                                    # (B,) in [-1, 1]
        return 0.45 * out["power"] + 0.40 * win_signed + 0.15 * share_signed       # (B,) in [-1, 1]


def compute_rl_power_target(batch, gamma=0.992):
    """RL time-discounted win + 32-turn territory/production advantage + 50-turn ship share target.

    Why this beats sparse `2*win - 1` alone:
      - `gamma ** turns_left` makes winning in 20 turns worth `+0.85` vs stalling 250 turns `+0.13`,
        directly curing late-game passivity and stack-hoarding!
      - 32-turn production share (60%) + planet share (40%) rewards capturing territory & production
        capacity even when spending ships temporarily dips raw ship count.
    """
    win_f = batch["win"].float()                                                   # (B,) in {0, 1}
    outcome = 2.0 * win_f - 1.0                                                    # (B,) in {-1, +1}
    ship_adv = 2.0 * batch["future_share"].float().clamp(0.0, 1.0) - 1.0           # (B,) in [-1, +1]

    if "turns_left" in batch:
        turns_left = batch["turns_left"].float().clamp(min=0.0)                    # (B,)
    else:
        turns_left = ((1.0 - batch["global"][:, 0].float().clamp(0.0, 1.0)) * 500.0)
    disc_outcome = (float(gamma) ** turns_left) * outcome                          # (B,) in [-1, +1]

    if "fut_global" in batch and "fut_planets" in batch and "fut_pmask" in batch:
        # Horizon -1 (+32 turns or terminal board): production is cols 7..10 (col 7 = me, 8..10 = enemies)
        fg_last = batch["fut_global"][:, -1].float()                               # (B, 20)
        my_prod = fg_last[:, 7].clamp(min=0.0)                                     # (B,)
        en_prod = fg_last[:, 8:11].clamp(min=0.0).sum(dim=-1)                      # (B,)
        prod_share = (my_prod / (my_prod + en_prod + 1e-6)).clamp(0.0, 1.0)        # (B,)

        # Planet ownership at horizon -1: col 12 = me (`COL_OWNER_START + 1`)
        fp_last = batch["fut_planets"][:, -1].float()                              # (B, 44, 146)
        pm_last = batch["fut_pmask"][:, -1].float()                                # (B, 44)
        my_planets = (fp_last[:, :, 12] * pm_last).sum(dim=-1)                     # (B,)
        tot_planets = pm_last.sum(dim=-1).clamp(min=1.0)                           # (B,)
        planet_share = (my_planets / tot_planets).clamp(0.0, 1.0)                  # (B,)

        territory_adv = 2.0 * (0.60 * prod_share + 0.40 * planet_share) - 1.0      # (B,) in [-1, +1]
    else:
        territory_adv = ship_adv

    return (0.55 * disc_outcome + 0.30 * territory_adv + 0.15 * ship_adv).clamp(-1.0, 1.0)  # (B,)


def power_critic_loss(
    critic,
    z_seq,
    win,
    future_share,
    valid_mask=None,
    td_target=None,
    rl_target=None,
    win_bce_weight=1.0,
):
    """Outcome + RL territory-shaped power-balance loss for `PowerCritic`."""
    out = critic(z_seq, valid_mask=valid_mask)
    win_f = win.float()                                                            # (B,)
    outcome = 2.0 * win_f - 1.0                                                    # (B,) in {-1, +1}
    if rl_target is not None:
        target_val = rl_target.float() if td_target is None else (0.5 * rl_target.float() + 0.5 * td_target.float())
    else:
        target_val = outcome if td_target is None else (0.5 * outcome + 0.5 * td_target.float())

    win_bce = F.binary_cross_entropy_with_logits(out["win_logit"].float(), win_f)
    power_mse = F.mse_loss(out["power"].float(), target_val)
    share_mse = F.mse_loss(out["share"].float(), future_share.float())
    win_acc = ((out["win_logit"] > 0) == (win_f > 0.5)).float().mean().item()

    total = float(win_bce_weight) * win_bce + 2.5 * power_mse + 2.0 * share_mse
    return total, {
        "c_bce": win_bce.item(),
        "c_pow": power_mse.item(),
        "c_acc": win_acc,
        "c_sh": share_mse.item() ** 0.5,
    }


class ConfidenceCritic(nn.Module):
    """Sequence Dream-Confidence Critic: rates how trustworthy a dreamed trajectory is.

    Takes the full imagined trajectory `(z_seq (B, L, 256), a_seq (B, L, 64))` plus
    explicit step-to-step latent jump norms `||z_k - z_{k-1}||` and predicts:
      - `conf_steps (B, L-1)` in `(0, 1)`: per-horizon trustworthiness
      - `conf (B,)`           in `(0, 1)`: holistic trajectory confidence
    """

    def __init__(
        self,
        d_dream=D_DREAM,
        d_act=D_ACTION,
        d_hidden=128,
        n_heads=4,
        n_layers=2,
        max_len=len(RTL_HORIZONS) + 2,
    ):
        super().__init__()
        self.d_dream = int(d_dream)
        self.d_act = int(d_act)
        self.config = {
            "d_dream": self.d_dream,
            "d_act": self.d_act,
            "d_hidden": int(d_hidden),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "max_len": int(max_len),
        }
        # Input per token: [z_k (256), a_k (64), step_delta_norm (1), drift_from_z0_norm (1)]
        self.seq = _SeqEncoder(
            self.d_dream + self.d_act + 2,
            d_hidden=d_hidden,
            n_heads=n_heads,
            n_layers=n_layers,
            max_len=max_len,
        )
        self.step_conf_head = nn.Linear(d_hidden, 1)
        self.traj_conf_head = nn.Linear(d_hidden, 1)

    def forward(self, z_seq, a_seq, valid_mask=None):
        """z_seq: (B, L, 256), a_seq: (B, L, 64) -> dict of confidence logits & probs."""
        B, L, D = z_seq.shape
        prev = torch.cat([z_seq[:, :1], z_seq[:, :-1]], dim=1)                     # (B, L, 256)
        step_jump = (z_seq - prev).pow(2).mean(dim=-1, keepdim=True).sqrt()        # (B, L, 1)
        drift_0 = (z_seq - z_seq[:, :1]).pow(2).mean(dim=-1, keepdim=True).sqrt()  # (B, L, 1)

        feats = torch.cat([z_seq, a_seq, step_jump, drift_0], dim=-1)              # (B, L, 322)
        toks, pooled = self.seq(feats, valid_mask=valid_mask)                      # (B, L, H), (B, H)

        step_logits = self.step_conf_head(toks[:, 1:]).squeeze(-1)                 # (B, L - 1)
        traj_logit = self.traj_conf_head(pooled).squeeze(-1)                       # (B,)
        return {
            "conf_step_logits": step_logits,                                       # (B, L - 1)
            "conf_steps": torch.sigmoid(step_logits),                              # (B, L - 1) in (0, 1)
            "conf_logit": traj_logit,                                              # (B,)
            "conf": torch.sigmoid(traj_logit),                                     # (B,) in (0, 1)
        }


def confidence_targets(z_hats, z_true, alpha=1.25):
    """Exact ground-truth dream confidence `c_true = exp(-alpha * per_step_mse)` in `(0, 1]`."""
    per_step_mse = (z_hats.detach().float() - z_true.detach().float()).pow(2).mean(dim=-1)  # (B, H)
    return torch.exp(-alpha * per_step_mse).clamp(0.01, 0.99)                      # (B, H)


def make_corrupted_rollouts(z_seq, a_seq, noise_std=0.6):
    """Create out-of-distribution / hallucinated trajectories (`c_true ~ 0.05`) for calibration.

    Mixes two realistic failure modes:
      - Half get shuffled future states from another game in the batch (inconsistent jump)
      - Half get cumulative Gaussian drift added across horizons (hallucination blur)
    """
    B, L, D = z_seq.shape
    z_bad = z_seq.detach().clone()                                                 # (B, L, D)
    a_bad = a_seq.detach().clone()                                                 # (B, L, d_act)
    half = B // 2
    if half > 0 and B > 1:
        perm = torch.roll(torch.arange(B, device=z_seq.device), shifts=1)
        z_bad[:half, 1:] = z_seq.detach()[perm[:half], 1:]
        a_bad[:half, 1:] = a_seq.detach()[perm[:half], 1:]
    ramp = torch.linspace(0.5, 2.0, L - 1, device=z_seq.device).view(1, L - 1, 1)  # (1, L-1, 1)
    z_bad[half:, 1:] = z_bad[half:, 1:] + torch.randn_like(z_bad[half:, 1:]) * (noise_std * ramp)
    c_bad = torch.full((B, L - 1), 0.05, device=z_seq.device, dtype=torch.float32) # (B, L-1)
    return z_bad, a_bad, c_bad


def confidence_critic_loss(conf_critic, z_seq, a_seq, c_true_steps, valid_mask):
    """Train `ConfidenceCritic` against exact per-horizon & trajectory dream-accuracy targets."""
    B, H = c_true_steps.shape
    seq_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=z_seq.device), valid_mask.bool()], dim=1)
    out = conf_critic(z_seq.detach(), a_seq.detach(), valid_mask=seq_mask)

    vm = valid_mask.float()                                                        # (B, H)
    vm_sum = vm.sum().clamp(min=1.0)
    step_bce = F.binary_cross_entropy_with_logits(
        out["conf_step_logits"].float(), c_true_steps.float(), reduction="none"
    )                                                                              # (B, H)
    step_loss = (step_bce * vm).sum() / vm_sum

    traj_target = (c_true_steps.float() * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)  # (B,)
    traj_loss = F.binary_cross_entropy_with_logits(out["conf_logit"].float(), traj_target)
    mae = (out["conf"].float() - traj_target).abs().mean().item()

    total = step_loss + traj_loss
    return total, {"cf_loss": total.item(), "cf_mae": mae, "cf_mean": out["conf"].mean().item()}


# =============================================================================
# 3. Risk-Aware Action Selection (Replacing Raw `argmax`)
# =============================================================================

def select_candidate(
    power,
    conf,
    beta=0.10,
    temp=0.003,
    top_p=0.55,
    hold_penalty=0.0,
    rng=None,
    deterministic=False,
):
    """Select a candidate plan using log-confidence diminishing-returns utility + top-p sampling.

    Utility:
        U_k = power_k + beta * ln(clamp(conf_k, 0.01, 1.0))  [- hold_penalty on candidate 0]

    Why `beta * ln(conf)`?
      - Smooth, strictly monotonic: still prefers higher confidence even among strong dreams
        (e.g. 0.90 vs 0.87 gives only a small +0.007 nudge at beta=0.20), so it never overrides
        a genuinely better tactical move.
      - Rapidly penalizes low-confidence hallucinations (conf=0.20 gives -0.32; conf=0.05 gives -0.60).
    """
    p_np = power.detach().float().cpu().numpy() if torch.is_tensor(power) else np.asarray(power, dtype=np.float32)
    c_np = conf.detach().float().cpu().numpy() if torch.is_tensor(conf) else np.asarray(conf, dtype=np.float32)
    K = len(p_np)
    log_conf = np.log(np.clip(c_np, 0.01, 1.0))                                    # (K,) in [-4.6, 0]
    utility = (p_np + float(beta) * log_conf).astype(np.float32)                   # (K,)
    if K > 1 and hold_penalty > 0.0:
        utility[0] -= float(hold_penalty)                                          # gentle tie-breaker vs HOLD (idx 0)

    order = np.argsort(utility)[::-1]                                              # (K,) descending
    if K == 1:
        return 0, None, utility, np.array([1.0], dtype=np.float32)

    if deterministic or temp <= 1e-4:
        chosen = int(order[0])
        runner_up = int(order[1])
        probs = np.zeros(K, dtype=np.float32)                                      # (K,)
        probs[chosen] = 1.0
        return chosen, runner_up, utility, probs

    scaled = (utility - utility.max()) / max(float(temp), 1e-4)                    # (K,)
    exp_u = np.exp(np.clip(scaled, -30.0, 0.0))                                    # (K,)
    probs = (exp_u / exp_u.sum()).astype(np.float32)                               # (K,)

    # Nucleus (top-p) filter so low-utility blunders have zero chance of being sampled
    sorted_probs = probs[order]                                                    # (K,)
    cum = np.cumsum(sorted_probs)                                                  # (K,)
    keep_n = max(1, int(np.searchsorted(cum, float(top_p)) + 1))
    keep_idx = order[:keep_n]
    filt_probs = np.zeros(K, dtype=np.float32)                                     # (K,)
    filt_probs[keep_idx] = probs[keep_idx]
    filt_probs /= filt_probs.sum()

    rng = rng if rng is not None else np.random.default_rng()
    chosen = int(rng.choice(K, p=filt_probs))
    runner_up = int(order[1]) if chosen == int(order[0]) else int(order[0])
    return chosen, runner_up, utility, filt_probs
