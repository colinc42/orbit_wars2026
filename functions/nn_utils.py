"""Shared PyTorch building blocks, geometry helpers, and training utilities.

Used by both `planner_approach/` and `graph_approach/` (as well as root shared
modules `critic.py` / `policy.py`) so approaches stay completely independent.
"""

import contextlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from functions.features import (
    COL_FORECAST_START,
    COL_OWNER_END,
    COL_OWNER_START,
    COL_SHIPS,
    N_PLAYER_CLASSES,
    PLANET_FEATS,
    POSITION_SCALE,
    PRODUCTION_SCALE,
    SHIP_SCALE,
)
from functions.sim import SUN_RADIUS

D_MODEL = 128
FORECAST_FEATS = PLANET_FEATS - COL_FORECAST_START  # 130
SUN_RADIUS_NORM = SUN_RADIUS / POSITION_SCALE       # 10 / 50 = 0.2 in [-1, 1] coords
MAP_GRID = 4                                        # 4x4 spatial summary target for z_global
WARMUP_STEPS = 250


def mlp(in_size, hidden_size, out_size):
    """Two-layer MLP (Linear -> GELU -> Linear) applied to the last dimension."""
    return nn.Sequential(
        nn.Linear(in_size, hidden_size),
        nn.GELU(),
        nn.Linear(hidden_size, out_size),
    )


def pairwise_geometry(planets):
    """Compute (B, 44, 44, 4) pairwise spatial features from normalized (x, y) in cols 0..1:
    [distance, dx, dy, signed clearance from sun along the segment i -> j].
    """
    xy = planets[:, :, :2]                                         # (B, 44, 2) in [-1, 1]
    diff = xy.unsqueeze(2) - xy.unsqueeze(1)                       # (B, 44, 44, 2) = p_i - p_j
    dx = -diff[..., 0]                                             # (B, 44, 44) = x_j - x_i
    dy = -diff[..., 1]                                             # (B, 44, 44) = y_j - y_i
    dist_sq = dx * dx + dy * dy                                    # (B, 44, 44)
    dist = torch.sqrt(dist_sq.clamp(min=1e-8))                     # (B, 44, 44)

    # Closest distance from origin (the sun at (0, 0) in normalized coords) to segment p_i -> p_j
    p_i = xy.unsqueeze(2)                                          # (B, 44, 1, 2)
    ab = -diff                                                     # (B, 44, 44, 2) = p_j - p_i
    t = (-(p_i[..., 0] * ab[..., 0] + p_i[..., 1] * ab[..., 1]) / dist_sq.clamp(min=1e-6)).clamp(0.0, 1.0)
    cx = p_i[..., 0] + t * ab[..., 0]                              # (B, 44, 44)
    cy = p_i[..., 1] + t * ab[..., 1]                              # (B, 44, 44)
    sun_clearance = torch.sqrt((cx * cx + cy * cy).clamp(min=1e-8)) - SUN_RADIUS_NORM  # < 0 means crosses sun

    return torch.stack([dist, dx, dy, sun_clearance], dim=-1)      # (B, 44, 44, 4)


def _mask_dynamic_features(planets, token_mask):
    """Zero out dynamic tactical columns (ships, owner, forecast) on masked slots.

    Geometric columns (x, y, vx, vy, orbit_r, is_orbiting, is_comet, radius,
    production, comet_turns_left) remain visible so masked planets keep spatial identity.
    """
    masked = planets.clone()                                       # (B, 44, 146)
    keep = ~token_mask                                             # (B, 44)
    masked[:, :, COL_SHIPS] = masked[:, :, COL_SHIPS] * keep
    masked[:, :, COL_OWNER_START:COL_OWNER_END] = (
        masked[:, :, COL_OWNER_START:COL_OWNER_END] * keep.unsqueeze(-1)
    )
    masked[:, :, COL_FORECAST_START:] = masked[:, :, COL_FORECAST_START:] * keep.unsqueeze(-1)
    return masked


def _spatial_board_target(planets, pmask):
    """Build a (B, 2 * 4 * 16 = 128) coarse 4x4 territorial target directly from planet tokens:
    log-scaled owned ships and owned production per (player class 1..4, 4x4 cell).
    Zero extra CPU cost: runs vectorized on GPU from existing batch tensors.
    """
    B, N, _ = planets.shape
    device = planets.device
    # Cols 0..1 are (x, y) in [-1, 1]; map to grid cell 0..3.
    col = ((planets[:, :, 0] + 1.0) * 0.5 * MAP_GRID).long().clamp(0, MAP_GRID - 1)   # (B, 44)
    row = ((planets[:, :, 1] + 1.0) * 0.5 * MAP_GRID).long().clamp(0, MAP_GRID - 1)   # (B, 44)
    cell = row * MAP_GRID + col                                                        # (B, 44) in 0..15

    owner_cls = planets[:, :, COL_OWNER_START:COL_OWNER_END].argmax(dim=-1)            # (B, 44) in 0..4
    valid_owned = pmask & (owner_cls > 0)                                              # (B, 44) exclude neutral/pad
    p_cls = (owner_cls - 1).clamp(min=0)                                               # (B, 44) in 0..3
    flat_idx = p_cls * (MAP_GRID * MAP_GRID) + cell                                    # (B, 44) in 0..63

    ships = torch.expm1(planets[:, :, COL_SHIPS].clamp(min=0.0) * SHIP_SCALE) * valid_owned
    prod = (planets[:, :, 8] * PRODUCTION_SCALE) * valid_owned

    n_bins = N_PLAYER_CLASSES * MAP_GRID * MAP_GRID                                    # 64
    ship_map = torch.zeros(B, n_bins, device=device, dtype=torch.float32)
    prod_map = torch.zeros(B, n_bins, device=device, dtype=torch.float32)
    ship_map.scatter_add_(1, flat_idx, ships)
    prod_map.scatter_add_(1, flat_idx, prod)

    return torch.cat([
        torch.log1p(ship_map) / SHIP_SCALE,                                            # (B, 64)
        torch.log1p(prod_map) / 4.0,                                                   # (B, 64)
    ], dim=-1)                                                                         # (B, 128)


def _vicreg_loss(z, std_target=1.0):
    """Variance + covariance regularization to prevent dimensional collapse in `z` (B, d)."""
    B, D = z.shape
    if B < 2:
        return z.sum() * 0.0
    zc = z - z.mean(dim=0, keepdim=True)                           # (B, D)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)         # (D,)
    var_loss = F.relu(std_target - std).mean()
    cov = (zc.T @ zc) / (B - 1)                                    # (D, D)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2)).sum() / D
    return var_loss + 0.1 * cov_loss


def default_precision(device):
    """Use bf16 on Ampere+ GPUs (sm_80+); use fp32 on Pascal/Turing/CPU where fp32 is faster."""
    if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        return "bf16"
    return "fp32"


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def autocast(device, precision):
    if precision == "bf16" and device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def lr_for_step(step, total_steps, base_lr, warmup=WARMUP_STEPS, min_ratio=0.05):
    if step <= warmup:
        return base_lr * step / max(warmup, 1)
    progress = min(1.0, (step - warmup) / max(total_steps - warmup, 1))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)))


def fmt_parts(parts):
    return "  ".join(f"{k} {v:.3f}" for k, v in parts.items())
