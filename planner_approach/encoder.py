"""Sensory Cortex: geometry-aware Transformer encoder over planets + global token.

Inputs (canonical player POV from `features.py` / `dataset.py`):
    planets  (B, 44, 146) float32   planet tokens (zero-padded)
    pmask    (B, 44) bool           True for real planets, False for padding
    global   (B, 20) float32        whole-game summary

Outputs:
    z_local   (B, 44, d)  per-planet embeddings (zeros on padding slots)
    z_global  (B, d)      LayerNorm'd global board representation

Key design choices:
  - Pairwise geometric attention bias: every attention head gets a learned bias
    from (distance, dx, dy, line-of-sight distance to sun) between each pair of
    planets — 100% permutation-equivariant and directly informative for flight
    times, reinforcement range, and sun blocking.
  - Anti-collapse pretraining (`EncoderPretrainer`):
      1. Masked tactical reconstruction on `z_local` (hides ships, owner, and
         forecast on 20% of real planets while keeping geometry visible, with
         10x weight on sparse non-zero incoming fleet spikes).
      2. Unmasked perceptual fidelity on `z_local` (keeps x, y, vx, vy, ships,
         and incoming threats linearly readable in frozen `z_local`).
      3. Multi-dimensional global targets on `z_global`: reconstructs all 20
         global features + a 4x4 spatial ship/production map computed on-GPU +
         VICReg variance/covariance regularization so `z_global` uses its full
         capacity instead of collapsing to a 1D win/loss axis.
      4. Auxiliary outcome (`win`, `future_share`) and behavior-cloning
         (`bc_gate`, `bc_frac`) heads.
"""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_PLANNER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PLANNER_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from functions.features import (
    COL_FORECAST_START,
    COL_OWNER_END,
    COL_OWNER_START,
    COL_SHIPS,
    GLOBAL_FEATS,
    INCOMING_FEATS,
    N_CLASSES,
    N_PLAYER_CLASSES,
    PLANET_FEATS,
)
from functions.nn_utils import (
    D_MODEL,
    FORECAST_FEATS,
    MAP_GRID,
    SUN_RADIUS_NORM,
    _mask_dynamic_features,
    _spatial_board_target,
    _vicreg_loss,
    mlp,
    pairwise_geometry,
)

N_LAYERS = 4
N_HEADS = 4
MLP_RATIO = 2


class Block(nn.Module):
    """Pre-norm Transformer block supporting pairwise geometric attention bias."""

    def __init__(self, d, n_heads, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = mlp(d, mlp_ratio * d, d)

    def forward(self, x, attn_bias):
        """x: (B, N, d), attn_bias: (B, H, N, N) float additive bias (-inf on padded keys)."""
        B, N, D = x.shape
        h = self.norm1(x)                                                              # (B, N, D)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)                   # (B, N, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)                                                    # each (B, N, H, Dh)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)              # each (B, H, N, Dh)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)             # (B, H, N, Dh)
        out = out.transpose(1, 2).contiguous().view(B, N, D)                           # (B, N, D)
        x = x + self.proj(out)                                                         # (B, N, D)
        return x + self.mlp(self.norm2(x))                                             # (B, N, D)


class StateEncoder(nn.Module):
    """Encodes a board state into per-planet `z_local` (B, 44, d) and `z_global` (B, d)."""

    def __init__(self, d=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.config = {"d": d, "n_layers": n_layers, "n_heads": n_heads, "mlp_ratio": mlp_ratio}

        self.planet_mlp = mlp(PLANET_FEATS, d, d)
        self.global_mlp = mlp(GLOBAL_FEATS, d, d)
        self.pair_mlp = mlp(4, 16, n_heads)                                            # pairwise geometry -> head bias
        self.mask_embed = nn.Parameter(0.02 * torch.randn(d))
        self.blocks = nn.ModuleList(Block(d, n_heads, mlp_ratio) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
        self.pool = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d))

    def forward(self, batch, token_mask=None):
        """Encode `batch` -> (z_local (B, 44, d), z_global (B, d))."""
        planets = batch["planets"].float()                                             # (B, 44, 146)
        pmask = batch["pmask"].bool()                                                  # (B, 44)
        glob = batch["global"].float()                                                 # (B, 20)
        B, N, _ = planets.shape

        # Compute pairwise geometric bias using clean (unmasked) coordinates.
        pair_bias = self.pair_mlp(pairwise_geometry(planets)).permute(0, 3, 1, 2)      # (B, H, 44, 44)
        attn_bias = torch.zeros(B, self.n_heads, N + 1, N + 1, device=planets.device, dtype=pair_bias.dtype)
        attn_bias[:, :, 1:, 1:] = pair_bias

        # Mask out padded planet keys so no real token attends to padding slots.
        key_pad = torch.cat([torch.zeros_like(pmask[:, :1]), ~pmask], dim=1)           # (B, 45) bool
        attn_bias = attn_bias.masked_fill(key_pad[:, None, None, :], float("-inf"))    # (B, H, 45, 45)

        if token_mask is not None:
            token_mask = token_mask.bool() & pmask                                     # (B, 44)
            planets = _mask_dynamic_features(planets, token_mask)                      # (B, 44, 146)

        p_tokens = self.planet_mlp(planets)                                            # (B, 44, d)
        if token_mask is not None:
            p_tokens = p_tokens + token_mask.unsqueeze(-1).to(p_tokens.dtype) * self.mask_embed

        g_token = self.global_mlp(glob).unsqueeze(1)                                   # (B, 1, d)
        x = torch.cat([g_token, p_tokens], dim=1)                                      # (B, 45, d)

        for block in self.blocks:
            x = block(x, attn_bias)                                                    # (B, 45, d)
        x = self.norm(x)                                                               # (B, 45, d)

        m = pmask.unsqueeze(-1).to(x.dtype)                                            # (B, 44, 1)
        z_local = x[:, 1:] * m                                                         # (B, 44, d)
        planet_mean = z_local.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)                 # (B, d)
        z_global = self.pool(torch.cat([x[:, 0], planet_mean], dim=-1))                # (B, d)
        return z_local, z_global


class EncoderPretrainer(nn.Module):
    """Multi-task pretrainer for `StateEncoder` preventing global & local collapse."""

    def __init__(self, encoder, mask_ratio=0.20):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        d = encoder.d

        # 1. Masked tactical reconstruction heads (read z_local on masked planets)
        self.owner_head = nn.Linear(d, N_CLASSES)
        self.ships_head = nn.Linear(d, 1)
        self.forecast_head = mlp(d, d, FORECAST_FEATS)

        # 2. Unmasked perceptual fidelity head (keeps x, y, vx, vy, ships + 4 incoming sums sharp)
        self.fidelity_head = nn.Linear(d, 9)

        # 3. Rich multi-dimensional global heads (prevent z_global rank collapse)
        self.global_recon_head = mlp(d, d, GLOBAL_FEATS)
        self.board_map_head = mlp(d, 2 * d, 2 * N_PLAYER_CLASSES * MAP_GRID * MAP_GRID)  # 128

        # 4. Auxiliary outcome heads (read z_global)
        self.win_head = nn.Linear(d, 1)
        self.share_head = nn.Linear(d, 1)

        # 5. Auxiliary per-planet behavior cloning heads (read z_local on unmasked owned planets)
        self.bc_launch_head = nn.Linear(d, 1)
        self.bc_frac_head = nn.Linear(d, 1)

    def sample_mask(self, pmask):
        """Randomly mask `mask_ratio` of real planets."""
        mask = (torch.rand_like(pmask, dtype=torch.float32) < self.mask_ratio) & pmask
        if not mask.any() and pmask.any():
            first_real = pmask.float().argmax(dim=1)
            mask[torch.arange(pmask.size(0), device=pmask.device), first_real] = True
        return mask

    def forward(self, batch, token_mask=None):
        """Run masked encoding + all pretraining heads. Returns (total_loss, metric_dict)."""
        pmask = batch["pmask"].bool()                                                  # (B, 44)
        if token_mask is None:
            token_mask = self.sample_mask(pmask)                                       # (B, 44)

        z_local, z_global = self.encoder(batch, token_mask=token_mask)                 # (B, 44, d), (B, d)
        planets = batch["planets"].float()                                             # (B, 44, 146)
        zero = z_global.sum() * 0.0

        # 1. Masked tactical reconstruction (with 10x weight on sparse non-zero incoming spikes)
        if token_mask.any():
            z_m = z_local[token_mask]                                                  # (M, d)
            p_m = planets[token_mask]                                                  # (M, 146)
            true_owner = p_m[:, COL_OWNER_START:COL_OWNER_END].argmax(dim=-1)          # (M,)
            owner_loss = F.cross_entropy(self.owner_head(z_m).float(), true_owner)
            ships_loss = F.mse_loss(self.ships_head(z_m).squeeze(-1).float(), p_m[:, COL_SHIPS])

            fc_pred = self.forecast_head(z_m).float()                                  # (M, 130)
            fc_true = p_m[:, COL_FORECAST_START:]                                      # (M, 130)
            inc_t = fc_true[:, :INCOMING_FEATS]
            inc_w = 1.0 + 10.0 * (inc_t > 0).float()                                   # upweight sparse spikes
            inc_loss = ((fc_pred[:, :INCOMING_FEATS] - inc_t).pow(2) * inc_w).mean()
            proj_loss = F.mse_loss(fc_pred[:, INCOMING_FEATS:], fc_true[:, INCOMING_FEATS:])
            forecast_loss = inc_loss + proj_loss
        else:
            owner_loss = ships_loss = forecast_loss = zero

        # 2. Unmasked perceptual fidelity (x, y, vx, vy, ships + max incoming per player class)
        unmasked = pmask & ~token_mask                                                 # (B, 44)
        if unmasked.any():
            p_u = planets[unmasked]                                                    # (U, 146)
            inc_u = p_u[:, COL_FORECAST_START : COL_FORECAST_START + INCOMING_FEATS].view(-1, 13, 4)
            inc_peak = inc_u.max(dim=1).values                                         # (U, 4)
            fid_target = torch.cat([p_u[:, :4], p_u[:, COL_SHIPS : COL_SHIPS + 1], inc_peak], dim=-1)  # (U, 9)
            fid_loss = F.mse_loss(self.fidelity_head(z_local[unmasked]).float(), fid_target)
        else:
            fid_loss = zero

        # 3. Global richness + spatial map + VICReg anti-collapse on z_global
        glob_loss = F.mse_loss(self.global_recon_head(z_global).float(), batch["global"].float())
        map_target = _spatial_board_target(planets, pmask)                             # (B, 128)
        map_loss = F.mse_loss(self.board_map_head(z_global).float(), map_target)
        reg_loss = _vicreg_loss(z_global.float())

        # 4. Auxiliary game outcomes from z_global
        win_loss = F.binary_cross_entropy_with_logits(
            self.win_head(z_global).squeeze(-1).float(), batch["win"].float()
        )
        share_loss = F.mse_loss(
            torch.sigmoid(self.share_head(z_global).squeeze(-1).float()), batch["future_share"].float()
        )

        # 5. Auxiliary per-planet behavior cloning on unmasked owned planets
        bc_mask = batch["owned_mask"].bool() & ~token_mask                             # (B, 44)
        if bc_mask.any():
            z_bc = z_local[bc_mask]                                                    # (K, d)
            launched = batch["launched"].float()[bc_mask]                              # (K,)
            bc_launch_loss = F.binary_cross_entropy_with_logits(
                self.bc_launch_head(z_bc).squeeze(-1).float(), launched
            )
            sent = launched > 0.5
            if sent.any():
                pred_frac = torch.sigmoid(self.bc_frac_head(z_bc[sent]).squeeze(-1).float())
                bc_frac_loss = F.mse_loss(pred_frac, batch["launch_frac"].float()[bc_mask][sent])
            else:
                bc_frac_loss = zero
        else:
            bc_launch_loss = bc_frac_loss = zero

        total = (
            owner_loss
            + 5.0 * ships_loss
            + 5.0 * forecast_loss
            + 5.0 * fid_loss
            + 3.0 * glob_loss
            + 5.0 * map_loss
            + 0.25 * reg_loss
            + win_loss
            + 5.0 * share_loss
            + bc_launch_loss
            + 2.0 * bc_frac_loss
        )
        parts = {
            "owner": owner_loss.item(),
            "ships": ships_loss.item(),
            "fc": forecast_loss.item(),
            "fid": fid_loss.item(),
            "glob": glob_loss.item(),
            "map": map_loss.item(),
            "reg": reg_loss.item(),
            "win": win_loss.item(),
            "share": share_loss.item(),
            "bc_gate": bc_launch_loss.item(),
            "bc_frac": bc_frac_loss.item(),
        }
        return total, parts


def load_encoder(path, device="cpu"):
    """Load a pretrained `StateEncoder` from a checkpoint saved by `train_encoder.py`."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    encoder = StateEncoder(**ckpt["config"]).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()
    return encoder
