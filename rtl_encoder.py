"""Brain-Inspired Two-Stage Sensory Encoder + Working-Memory Compressor for RTL Agent.

Stage 1 — `SensoryEncoder` (pretrained offline, then FROZEN):
    Stateless Spatial-Graph Transformer combining the best spatial biases of
    `graph_approach/` (5-feature flight-time edges, 12-turn local tactical
    neighborhood, untouched linear driver bypass) with fast single-frame
    inference (so recalled memory anchors encode in 1 step with zero warmup).
    Decoupled widths:
        planets (B, 44, 146), pmask (B, 44), global (B, 20)
            -> z_local  (B, 44, d_local=32)   compact per-planet features
            -> z_global (B, d_global=64)      LayerNorm'd global board summary

Stage 2 — `MemoryCompressor` + `DreamDecoder` (PLASTIC — learns jointly with agent):
    Uses `n_queries` (default 6, adjustable) context-conditioned cross-attention
    "working-memory slots" + per-planet salience bias to prioritize the most
    tactically active planets and pack everything into one flat vector:
        (z_local (B, 44, 32), z_global (B, 64), pmask (B, 44))
            -> z_dream (B, d_dream=256)
            -> attn    (B, n_queries, 44)     interpretable attention spotlight

    Layout of `z_dream (B, 256)`:
        z_dream[:, :d_global]  -> frozen `z_global` (64): drift-free coarse anchor
                                  so replay-memory cosine search never loses track
        z_dream[:, d_global:]  -> plastic prioritized planet slots (192): evolves
                                  with the agent and reconsolidates on recall!

    `DreamDecoder` acts as the internal "visual experience" head + anti-collapse
    regularizer (reconstructing global state, 4x4 territorial map, and per-slot
    planet summaries + slot diversity + VICReg on the plastic slice).
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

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
    POSITION_SCALE,
    RADIUS_SCALE,
)
from functions.nn_utils import (
    FORECAST_FEATS,
    MAP_GRID,
    _mask_dynamic_features,
    _spatial_board_target,
    _vicreg_loss,
    mlp,
    pairwise_geometry,
)

# Default hyperparameters (all saved inside checkpoints & easily adjustable)
D_LOCAL = 32
D_GLOBAL = 64
D_DREAM = 256
N_LOCAL_LAYERS = 2
N_GLOBAL_LAYERS = 2
N_HEADS = 4
MLP_RATIO = 3
N_QUERIES = 6
D_SLOT = 32
ATTN_TEMP = 0.7

EDGE_FEATS = 5            # [dist, dx, dy, sun_clearance, est_turns_norm]
DYN_SUMMARY_FEATS = 15    # [ships(1), owner(5), peak_inc(4), near_inc_1_3(4), end_proj_ships(1)]
N_CONCEPTS = 4            # [game_phase, ship_advantage, action_tempo, imminent_danger]
CONCEPT_NAMES = ("game_phase", "ship_advantage", "action_tempo", "imminent_danger")
REF_FLEET_SPEED = 3.5     # typical combat fleet speed (board units / turn)
LOCAL_FLIGHT_TURNS = 12.0 # local neighborhood radius in estimated flight turns


# -----------------------------------------------------------------------------
# Spatial graph & planet summary helpers
# -----------------------------------------------------------------------------

def build_spatial_edges(planets, pmask, local_turns=LOCAL_FLIGHT_TURNS):
    """Build 5-feature flight-time edge tensor + 12-turn local tactical neighborhood.

    Reads only static geometry (x, y in cols 0..1 and radius in col 7), so masked
    tactical features never leak into graph construction.

    Returns:
        edge_feats: (B, 44, 44, 5) float32  [dist, dx, dy, sun_clearance, est_turns_norm]
        local_mask: (B, 44, 44) bool        True when j is a real planet within `local_turns` (or i==j)
    """
    B, N, _ = planets.shape
    m = pmask.bool()                                                               # (B, 44)
    valid_pair = m.unsqueeze(2) & m.unsqueeze(1)                                   # (B, 44, 44)
    eye = torch.eye(N, dtype=torch.bool, device=planets.device).unsqueeze(0)       # (1, 44, 44)

    clean = planets * m.unsqueeze(-1).to(planets.dtype)                            # (B, 44, 146)
    geom = pairwise_geometry(clean)                                                # (B, 44, 44, 4)

    dist_board = geom[..., 0] * POSITION_SCALE                                     # (B, 44, 44)
    radii_board = clean[:, :, 7] * RADIUS_SCALE                                    # (B, 44)
    gap = (dist_board - radii_board.unsqueeze(2) - radii_board.unsqueeze(1)).clamp(min=0.0)
    est_turns = gap / REF_FLEET_SPEED                                              # (B, 44, 44)
    est_turns_norm = (est_turns / 30.0).clamp(max=2.0)                             # (B, 44, 44)

    edge_feats = torch.cat([geom, est_turns_norm.unsqueeze(-1)], dim=-1)           # (B, 44, 44, 5)
    edge_feats = edge_feats * valid_pair.unsqueeze(-1).to(edge_feats.dtype)        # (B, 44, 44, 5)
    local_mask = (valid_pair & (est_turns <= local_turns)) | eye                   # (B, 44, 44)
    return edge_feats, local_mask


def extract_planet_summary(planets):
    """Compact (B, 44, 15) tactical summary per planet for `DreamDecoder` slot grounding:
    [ships(1), owner_onehot(5), peak_incoming(4), near_incoming_1_to_3(4), end_proj_ships(1)].
    """
    B, N, _ = planets.shape
    ships = planets[:, :, COL_SHIPS : COL_SHIPS + 1]                               # (B, 44, 1)
    owner = planets[:, :, COL_OWNER_START:COL_OWNER_END]                           # (B, 44, 5)
    inc = planets[:, :, COL_FORECAST_START : COL_FORECAST_START + INCOMING_FEATS]  # (B, 44, 52)
    inc_3d = inc.view(B, N, 13, N_PLAYER_CLASSES)                                  # (B, 44, 13, 4)
    inc_peak = inc_3d.max(dim=2).values                                            # (B, 44, 4)
    inc_near = inc_3d[:, :, :3, :].mean(dim=2)                                     # (B, 44, 4)
    proj_end = planets[:, :, -1:]                                                  # (B, 44, 1)
    return torch.cat([ships, owner, inc_peak, inc_near, proj_end], dim=-1)         # (B, 44, 15)


class SpatialBlock(nn.Module):
    """Pre-norm spatial graph-attention block with additive pairwise edge bias."""

    def __init__(self, d, n_heads, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = mlp(d, mlp_ratio * d, d)

    def forward(self, x, attn_bias):
        """x: (B, N, d), attn_bias: (B, H, N, N) float additive bias (-inf on masked edges)."""
        B, N, D = x.shape
        h = self.norm1(x)                                                          # (B, N, D)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)               # (B, N, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)                                                # each (B, N, H, Dh)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)          # each (B, H, N, Dh)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)         # (B, H, N, Dh)
        out = out.transpose(1, 2).contiguous().view(B, N, D)                       # (B, N, D)
        x = x + self.proj(out)                                                     # (B, N, D)
        return x + self.ffn(self.norm2(x))                                         # (B, N, D)


# -----------------------------------------------------------------------------
# Stage 1: Stateless Spatial-Graph Sensory Encoder (Frozen after pretraining)
# -----------------------------------------------------------------------------

class SensoryEncoder(nn.Module):
    """Stateless spatial-graph encoder with decoupled `(d_local, d_global)` outputs.

    Pipeline:
      1. Untouched linear driver skip + planet MLP -> `(B, 44, d_local)`.
      2. `n_local_layers` local graph-attention blocks restricted to 12-turn neighbors.
      3. `n_global_layers` global graph-attention blocks over all real planets + global token.
      4. Residual linear driver skip fused into `z_local (B, 44, d_local)`.
      5. Rich global readout (`[g_tok, mean(z_local), max(z_local), global_skip]`) -> `z_global (B, d_global)`.
    """

    def __init__(
        self,
        d_local=D_LOCAL,
        d_global=D_GLOBAL,
        n_local_layers=N_LOCAL_LAYERS,
        n_global_layers=N_GLOBAL_LAYERS,
        n_heads=N_HEADS,
        mlp_ratio=MLP_RATIO,
        local_turns=LOCAL_FLIGHT_TURNS,
    ):
        super().__init__()
        if d_local % n_heads != 0:
            raise ValueError(f"d_local ({d_local}) must be divisible by n_heads ({n_heads})")
        self.d_local = d_local
        self.d_global = d_global
        self.d = d_local  # alias for convenience
        self.n_heads = n_heads
        self.local_turns = float(local_turns)
        self.config = {
            "d_local": d_local,
            "d_global": d_global,
            "n_local_layers": n_local_layers,
            "n_global_layers": n_global_layers,
            "n_heads": n_heads,
            "mlp_ratio": mlp_ratio,
            "local_turns": self.local_turns,
        }

        # Per-planet input embedding + pure linear driver skip (preserves exact numeric features)
        self.planet_mlp = mlp(PLANET_FEATS, max(64, 2 * d_local), d_local)
        self.driver_skip = nn.Linear(PLANET_FEATS, d_local)
        self.mask_embed = nn.Parameter(0.02 * torch.randn(d_local))

        # Local flight-time neighborhood blocks (tactical micro interactions)
        self.local_edge_mlp = mlp(EDGE_FEATS, 16, n_heads)
        self.local_blocks = nn.ModuleList(
            SpatialBlock(d_local, n_heads, mlp_ratio) for _ in range(n_local_layers)
        )
        self.local_norm = nn.LayerNorm(d_local)

        # Global board blocks (macro propagation with global token)
        self.global_tok_mlp = mlp(GLOBAL_FEATS, d_global, d_local)
        self.global_edge_mlp = mlp(EDGE_FEATS, 16, n_heads)
        self.global_blocks = nn.ModuleList(
            SpatialBlock(d_local, n_heads, mlp_ratio) for _ in range(n_global_layers)
        )
        self.out_local_norm = nn.LayerNorm(d_local)

        # Decoupled global readout: [g_tok (d_local), mean (d_local), max (d_local), glob_skip (d_global)]
        self.global_skip = mlp(GLOBAL_FEATS, d_global, d_global)
        self.global_pool = nn.Sequential(
            mlp(3 * d_local + d_global, 2 * d_global, d_global),
            nn.LayerNorm(d_global),
        )

    def forward(self, batch, token_mask=None):
        """Encode `batch` -> `(z_local (B, 44, d_local), z_global (B, d_global))`."""
        planets_raw = batch["planets"].float()                                     # (B, 44, 146)
        pmask = batch["pmask"].bool()                                              # (B, 44)
        glob = batch["global"].float()                                             # (B, 20)
        B, N, _ = planets_raw.shape
        m_raw = pmask.unsqueeze(-1).to(planets_raw.dtype)                          # (B, 44, 1)

        # 1. Build clean spatial graph from unmasked geometry
        planets_clean = planets_raw * m_raw                                        # (B, 44, 146)
        edge_feats, local_mask = build_spatial_edges(planets_clean, pmask, local_turns=self.local_turns)

        if token_mask is not None:
            token_mask = token_mask.bool() & pmask                                 # (B, 44)
            planets_in = _mask_dynamic_features(planets_clean, token_mask)         # (B, 44, 146)
        else:
            planets_in = planets_clean

        # 2. Input projection + untouched linear driver bypass
        p_tokens = self.planet_mlp(planets_in)                                     # (B, 44, d_local)
        driver = self.driver_skip(planets_in)                                      # (B, 44, d_local)
        if token_mask is not None:
            tm = token_mask.unsqueeze(-1).to(p_tokens.dtype)                       # (B, 44, 1)
            p_tokens = p_tokens + tm * self.mask_embed
            driver = driver * (1.0 - tm)
        m = pmask.unsqueeze(-1).to(p_tokens.dtype)                                 # (B, 44, 1)
        p_tokens = p_tokens * m                                                    # (B, 44, d_local)
        driver = driver * m                                                        # (B, 44, d_local)

        # 3. Local flight-time graph attention (only within 12-turn neighborhoods)
        local_bias = self.local_edge_mlp(edge_feats).permute(0, 3, 1, 2)           # (B, H, 44, 44)
        local_bias = local_bias.masked_fill(~local_mask.unsqueeze(1), float("-inf"))
        x_p = p_tokens                                                             # (B, 44, d_local)
        for block in self.local_blocks:
            x_p = block(x_p, local_bias)                                           # (B, 44, d_local)
        x_p = self.local_norm(x_p) * m                                             # (B, 44, d_local)

        # 4. Global spatial graph attention across all real planets + global token
        g_pair = self.global_edge_mlp(edge_feats).permute(0, 3, 1, 2)              # (B, H, 44, 44)
        g_bias = torch.zeros(B, self.n_heads, N + 1, N + 1, device=planets_raw.device, dtype=g_pair.dtype)
        g_bias[:, :, 1:, 1:] = g_pair
        key_pad = torch.cat([torch.zeros_like(pmask[:, :1]), ~pmask], dim=1)       # (B, 45)
        g_bias = g_bias.masked_fill(key_pad[:, None, None, :], float("-inf"))      # (B, H, 45, 45)

        g_tok = self.global_tok_mlp(glob).unsqueeze(1)                             # (B, 1, d_local)
        x = torch.cat([g_tok, x_p], dim=1)                                         # (B, 45, d_local)
        for block in self.global_blocks:
            x = block(x, g_bias)                                                   # (B, 45, d_local)

        # 5. Final per-planet embeddings (with linear driver residual) and decoupled global readout
        z_local = self.out_local_norm(x[:, 1:] + driver) * m                       # (B, 44, d_local)
        n_real = m.sum(dim=1).clamp(min=1.0)                                       # (B, 1)
        p_mean = z_local.sum(dim=1) / n_real                                       # (B, d_local)
        p_max = z_local.masked_fill(~pmask.unsqueeze(-1), -1e4).max(dim=1).values  # (B, d_local)
        p_max = torch.where(pmask.any(dim=1, keepdim=True), p_max, torch.zeros_like(p_max))
        g_skip = self.global_skip(glob)                                            # (B, d_global)
        z_global = self.global_pool(torch.cat([x[:, 0], p_mean, p_max, g_skip], dim=-1))  # (B, d_global)
        return z_local, z_global


class SensoryPretrainer(nn.Module):
    """Multi-task anti-collapse pretrainer for decoupled `SensoryEncoder`."""

    def __init__(self, encoder, mask_ratio=0.20):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        dl, dg = encoder.d_local, encoder.d_global

        # 1. Masked tactical reconstruction from z_local (d_local)
        self.owner_head = nn.Linear(dl, N_CLASSES)
        self.ships_head = nn.Linear(dl, 1)
        self.forecast_head = mlp(dl, max(64, 2 * dl), FORECAST_FEATS)

        # 2. Unmasked perceptual fidelity from z_local (x, y, vx, vy, ships + 4 peak incoming)
        self.fidelity_head = nn.Linear(dl, 9)

        # 3. Global richness + 4x4 spatial map + VICReg on z_global (d_global)
        self.global_recon_head = mlp(dg, dg, GLOBAL_FEATS)
        self.board_map_head = mlp(dg, 2 * dg, 2 * N_PLAYER_CLASSES * MAP_GRID * MAP_GRID)  # 128

        # 4. Auxiliary game outcome heads from z_global
        self.win_head = nn.Linear(dg, 1)
        self.share_head = nn.Linear(dg, 1)

        # 5. Auxiliary per-planet behavior cloning from z_local (conditioned on z_global)
        self.bc_launch_head = mlp(dl + dg, dg, 1)
        self.bc_frac_head = mlp(dl + dg, dg, 1)

    def sample_mask(self, pmask):
        mask = (torch.rand_like(pmask, dtype=torch.float32) < self.mask_ratio) & pmask
        if not mask.any() and pmask.any():
            first_real = pmask.float().argmax(dim=1)
            mask[torch.arange(pmask.size(0), device=pmask.device), first_real] = True
        return mask

    def forward(self, batch, token_mask=None):
        """Run masked encoding + all pretraining heads. Returns `(total_loss, metric_dict)`."""
        pmask = batch["pmask"].bool()                                              # (B, 44)
        if token_mask is None:
            token_mask = self.sample_mask(pmask)                                   # (B, 44)

        z_local, z_global = self.encoder(batch, token_mask=token_mask)             # (B, 44, dl), (B, dg)
        planets = batch["planets"].float()                                         # (B, 44, 146)
        zero = z_global.sum() * 0.0

        # 1. Masked tactical reconstruction (10x weight on sparse non-zero incoming fleet spikes)
        if token_mask.any():
            z_m = z_local[token_mask]                                              # (M, dl)
            p_m = planets[token_mask]                                              # (M, 146)
            true_owner = p_m[:, COL_OWNER_START:COL_OWNER_END].argmax(dim=-1)      # (M,)
            owner_loss = F.cross_entropy(self.owner_head(z_m).float(), true_owner)
            ships_loss = F.mse_loss(self.ships_head(z_m).squeeze(-1).float(), p_m[:, COL_SHIPS])

            fc_pred = self.forecast_head(z_m).float()                              # (M, 130)
            fc_true = p_m[:, COL_FORECAST_START:]                                  # (M, 130)
            inc_t = fc_true[:, :INCOMING_FEATS]                                    # (M, 52)
            inc_w = 1.0 + 10.0 * (inc_t > 0).float()                               # (M, 52)
            inc_loss = ((fc_pred[:, :INCOMING_FEATS] - inc_t).pow(2) * inc_w).mean()
            proj_loss = F.mse_loss(fc_pred[:, INCOMING_FEATS:], fc_true[:, INCOMING_FEATS:])
            forecast_loss = inc_loss + proj_loss
        else:
            owner_loss = ships_loss = forecast_loss = zero

        # 2. Unmasked perceptual fidelity on z_local
        unmasked = pmask & ~token_mask                                             # (B, 44)
        if unmasked.any():
            p_u = planets[unmasked]                                                # (U, 146)
            inc_u = p_u[:, COL_FORECAST_START : COL_FORECAST_START + INCOMING_FEATS].view(-1, 13, 4)
            inc_peak = inc_u.max(dim=1).values                                     # (U, 4)
            fid_target = torch.cat([p_u[:, :4], p_u[:, COL_SHIPS : COL_SHIPS + 1], inc_peak], dim=-1)  # (U, 9)
            fid_loss = F.mse_loss(self.fidelity_head(z_local[unmasked]).float(), fid_target)
        else:
            fid_loss = zero

        # 3. Global richness + 4x4 territorial map + VICReg on z_global
        glob_loss = F.mse_loss(self.global_recon_head(z_global).float(), batch["global"].float())
        map_target = _spatial_board_target(planets, pmask)                         # (B, 128)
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
        bc_mask = batch["owned_mask"].bool() & ~token_mask                         # (B, 44)
        if bc_mask.any():
            zg_exp = z_global.unsqueeze(1).expand(-1, z_local.size(1), -1)         # (B, 44, dg)
            z_bc = torch.cat([z_local[bc_mask], zg_exp[bc_mask]], dim=-1)          # (K, dl + dg)
            launched = batch["launched"].float()[bc_mask]                          # (K,)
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


def load_sensory_encoder(path, device="cpu"):
    """Load a pretrained frozen `SensoryEncoder` from a checkpoint saved by `train_rtl_encoder.py`."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    encoder = SensoryEncoder(**ckpt["config"]).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()
    return encoder


# -----------------------------------------------------------------------------
# Stage 2: Plastic Working-Memory Compressor + Internal "Visual" DreamDecoder
# -----------------------------------------------------------------------------

class MemoryCompressor(nn.Module):
    """Compresses `(z_local (B, 44, dl), z_global (B, dg))` into one flat `z_dream (B, d_dream)`.

    Uses `n_queries` (adjustable, default 6) context-conditioned learned cross-attention
    queries + a learned per-planet salience bias to selectively prioritize the most
    important planets.

    Output layout (default 256):
        z_dream[:, :d_global] -> frozen `z_global` anchor (64) — never drifts!
        z_dream[:, d_global:] -> plastic prioritized planet slots (192) — learns & reconsolidates!
    """

    def __init__(
        self,
        d_local=D_LOCAL,
        d_global=D_GLOBAL,
        n_queries=N_QUERIES,
        d_slot=D_SLOT,
        d_dream=D_DREAM,
        attn_temp=ATTN_TEMP,
    ):
        super().__init__()
        if d_dream <= d_global:
            raise ValueError(f"d_dream ({d_dream}) must be strictly larger than d_global ({d_global})")
        self.d_local = d_local
        self.d_global = d_global
        self.n_queries = int(n_queries)
        self.d_slot = int(d_slot)
        self.d_dream = int(d_dream)
        self.d_plastic = self.d_dream - self.d_global
        self.attn_temp = float(attn_temp)
        self.config = {
            "d_local": d_local,
            "d_global": d_global,
            "n_queries": self.n_queries,
            "d_slot": self.d_slot,
            "d_dream": self.d_dream,
            "attn_temp": self.attn_temp,
        }

        # Learned working-memory query prototypes + context modulation from z_global
        self.base_queries = nn.Parameter(0.02 * torch.randn(1, self.n_queries, self.d_slot))
        self.global_to_q = mlp(d_global, d_global, self.n_queries * self.d_slot)

        # Per-planet salience scorer (urgency bias added before softmax)
        self.salience_mlp = mlp(d_local, max(32, d_local), 1)

        # Cross-attention key/value projections over z_local
        self.k_proj = nn.Linear(d_local, self.d_slot)
        self.v_proj = nn.Linear(d_local, self.d_slot)
        self.slot_norm1 = nn.LayerNorm(self.d_slot)
        self.slot_ffn = mlp(self.d_slot, 2 * self.d_slot, self.d_slot)
        self.slot_norm2 = nn.LayerNorm(self.d_slot)

        raw_slots_dim = self.n_queries * self.d_slot
        self.slot_out_proj = (
            nn.Identity() if raw_slots_dim == self.d_plastic else nn.Linear(raw_slots_dim, self.d_plastic)
        )
        self.plastic_norm = nn.LayerNorm(self.d_plastic)

    def forward(self, z_local, z_global, pmask):
        """Compress sensory representation -> `(z_dream (B, d_dream), attn (B, n_queries, 44))`."""
        B, N, _ = z_local.shape
        pm = pmask.bool()                                                          # (B, 44)

        # 1. Context-conditioned working-memory queries: (B, M, d_slot)
        q_mod = self.global_to_q(z_global).view(B, self.n_queries, self.d_slot)    # (B, M, d_slot)
        q = self.base_queries + q_mod                                              # (B, M, d_slot)

        # 2. Cross-attention over real planets with learned salience spotlight bias
        k = self.k_proj(z_local)                                                   # (B, 44, d_slot)
        v = self.v_proj(z_local)                                                   # (B, 44, d_slot)
        salience = self.salience_mlp(z_local).squeeze(-1)                          # (B, 44)

        scale = math.sqrt(self.d_slot) * max(self.attn_temp, 0.1)
        logits = torch.bmm(q, k.transpose(1, 2)) / scale + salience.unsqueeze(1)   # (B, M, 44)
        logits = logits.masked_fill(~pm.unsqueeze(1), float("-inf"))               # (B, M, 44)
        attn = torch.softmax(logits, dim=-1)                                       # (B, M, 44)
        attn = torch.where(pm.any(dim=1, keepdim=True).unsqueeze(-1), attn, torch.zeros_like(attn))

        # 3. Extract & refine M prioritized planet slots
        slots = torch.bmm(attn, v)                                                 # (B, M, d_slot)
        slots = self.slot_norm2(slots + self.slot_ffn(self.slot_norm1(slots)))     # (B, M, d_slot)

        # 4. Pack: [frozen z_global anchor | plastic prioritized planet slots]
        z_plastic = self.plastic_norm(self.slot_out_proj(slots.reshape(B, -1)))    # (B, d_dream - d_global)
        z_dream = torch.cat([z_global, z_plastic], dim=-1)                         # (B, d_dream)
        return z_dream, attn


def slot_diversity_loss(attn):
    """Encourage the M working-memory queries to attend to distinct planets.

    Args:
        attn: (B, M, 44) softmax attention weights from `MemoryCompressor`.
    Returns:
        scalar mean squared off-diagonal cosine overlap between query distributions.
    """
    M = attn.size(1)
    if M <= 1:
        return attn.sum() * 0.0
    normed = F.normalize(attn.float(), dim=-1, eps=1e-6)                           # (B, M, 44)
    gram = torch.bmm(normed, normed.transpose(1, 2))                               # (B, M, M)
    eye = torch.eye(M, device=attn.device, dtype=gram.dtype).unsqueeze(0)          # (1, M, M)
    off = gram * (1.0 - eye)                                                       # (B, M, M)
    return off.pow(2).sum(dim=(1, 2)).mean() / (M * (M - 1))


class DreamDecoder(nn.Module):
    """Internal "visual experience" decoder & anti-collapse regularizer on `z_dream (B, 256)`.

    Can be applied both to:
      - Real encoded `z_dream` during training (keeps the plastic 192-dim slice rich
        and grounded in actual board & prioritized planet facts), and
      - Imagined future `z_hat` from the LSTM World Model (lets you inspect what the
        model is visually picturing several steps into the future!).
    """

    def __init__(self, d_dream=D_DREAM, d_global=D_GLOBAL, n_queries=N_QUERIES):
        super().__init__()
        self.d_dream = int(d_dream)
        self.d_global = int(d_global)
        self.n_queries = int(n_queries)
        self.config = {"d_dream": self.d_dream, "d_global": self.d_global, "n_queries": self.n_queries}

        self.global_head = mlp(d_dream, d_dream // 2, GLOBAL_FEATS)
        self.board_map_head = mlp(d_dream, d_dream, 2 * N_PLAYER_CLASSES * MAP_GRID * MAP_GRID)  # 128
        self.slot_summary_head = mlp(d_dream, d_dream, self.n_queries * DYN_SUMMARY_FEATS)

    def forward(self, z_dream):
        """Decode `z_dream (B, d_dream)` -> dict of reconstructed board/slot summaries."""
        B = z_dream.size(0)
        return {
            "global": self.global_head(z_dream),                                   # (B, 20)
            "board_map": self.board_map_head(z_dream),                             # (B, 128)
            "slot_summary": self.slot_summary_head(z_dream).view(B, self.n_queries, DYN_SUMMARY_FEATS),  # (B, M, 15)
        }


def dream_grounding_loss(decoder, z_dream, attn, batch, concept_axes=None):
    """Auxiliary reconstruction + slot-diversity + VICReg (+ optional linear concept axes) loss.

    Args:
        decoder:      `DreamDecoder`
        z_dream:      (B, d_dream) output of `MemoryCompressor`
        attn:         (B, M, 44) attention weights from `MemoryCompressor`
        batch:        raw batch dict (`planets`, `pmask`, `global`)
        concept_axes: optional `ConceptAxes` linear probe organizing semantic directions
    Returns:
        `(total_loss, parts_dict)`
    """
    preds = decoder(z_dream)
    planets = batch["planets"].float()                                             # (B, 44, 146)
    pmask = batch["pmask"].bool()                                                  # (B, 44)

    glob_loss = F.mse_loss(preds["global"].float(), batch["global"].float())
    map_target = _spatial_board_target(planets, pmask)                             # (B, 128)
    map_loss = F.mse_loss(preds["board_map"].float(), map_target)

    # Attention-weighted true 15-dim summary of the planets each slot prioritized
    planet_dyn = extract_planet_summary(planets)                                   # (B, 44, 15)
    slot_target = torch.bmm(attn.detach().float(), planet_dyn)                     # (B, M, 15)
    slot_loss = F.mse_loss(preds["slot_summary"].float(), slot_target)

    div_loss = slot_diversity_loss(attn)
    z_plastic = z_dream[:, decoder.d_global :].float()                             # (B, d_plastic)
    vicreg_loss = _vicreg_loss(z_plastic)

    concept_loss = z_dream.sum() * 0.0
    if concept_axes is not None:
        c_targets = extract_concept_targets(batch)                                 # (B, 4)
        c_pred = concept_axes(z_dream).float()                                     # (B, 4)
        concept_loss = F.mse_loss(c_pred, c_targets)

    total = glob_loss + 2.0 * map_loss + 3.0 * slot_loss + 0.5 * div_loss + 0.25 * vicreg_loss + 0.20 * concept_loss
    return total, {
        "d_glob": glob_loss.item(),
        "d_map": map_loss.item(),
        "d_slot": slot_loss.item(),
        "d_div": div_loss.item(),
        "d_vic": vicreg_loss.item(),
        "d_con": concept_loss.item(),
    }


def extract_concept_targets(batch):
    """Extract 4 interpretable linear concept targets `(B, 4)` directly from canonical batch tensors:
      0. game_phase      in [0, 1]:  step / 500 (temporal location within a game)
      1. ship_advantage  in [-1, 1]: (my_ships - enemy_ships) / (my_ships + enemy_ships + 1)
      2. action_tempo    in [0, 1]:  fraction of real planets with active incoming fleets (or launches)
      3. imminent_danger in [0, 1]:  peak near-term (turns 1..3) enemy incoming ships on my planets
    """
    glob = batch["global"].float()                                                 # (B, 20)
    planets = batch["planets"].float()                                             # (B, 44, 146)
    pmask = batch["pmask"].bool()                                                  # (B, 44)
    B, N, _ = planets.shape

    # 0. Temporal position in the game: global col 0 is already `step / 500`
    phase = glob[:, 0].clamp(0.0, 1.0)                                             # (B,)

    # 1. Ship balance from global cols 3..6 (`log1p(ships) / 8` for [me, en+1, en+2, en+3])
    ships_4 = torch.expm1(glob[:, 3:7].clamp(min=0.0) * 8.0)                       # (B, 4)
    my_s = ships_4[:, 0]                                                           # (B,)
    en_s = ships_4[:, 1:].sum(dim=-1)                                              # (B,)
    advantage = ((my_s - en_s) / (my_s + en_s + 1.0)).clamp(-1.0, 1.0)             # (B,)

    # 2. Action tempo: fraction of owned planets launching (if labels present) else incoming activity
    if "launched" in batch and "owned_mask" in batch:
        owned = batch["owned_mask"].bool()                                         # (B, 44)
        n_own = owned.sum(dim=1).float().clamp(min=1.0)                            # (B,)
        tempo = ((batch["launched"].float() * owned.float()).sum(dim=1) / n_own).clamp(0.0, 1.0)
    else:
        inc_any = (planets[:, :, COL_FORECAST_START : COL_FORECAST_START + INCOMING_FEATS].sum(dim=-1) > 0) & pmask
        tempo = (inc_any.float().sum(dim=1) / pmask.float().sum(dim=1).clamp(min=1.0)).clamp(0.0, 1.0)

    # 3. Imminent danger: max enemy incoming ships in turns 1..3 hitting my planets (normalized ~ [0, 1])
    inc_3d = planets[:, :, COL_FORECAST_START : COL_FORECAST_START + INCOMING_FEATS].view(B, N, 13, N_PLAYER_CLASSES)
    en_near = inc_3d[:, :, :3, 1:].amax(dim=(2, 3))                                # (B, 44) max enemy incoming 1..3t
    my_planets = (planets[:, :, COL_OWNER_START + 1] > 0.5) & pmask                # (B, 44) owner class 1 = me
    danger = (en_near * my_planets.float()).amax(dim=1).clamp(0.0, 1.0)            # (B,)

    return torch.stack([phase, advantage, tempo, danger], dim=-1)                  # (B, 4)


class ConceptAxes(nn.Module):
    """Pure linear probe on `z_dream[:, d_global:]` -> 4 semantic concept axes.

    Because this projection is strictly linear (`y = W @ z_plastic + b`), each row
    of `W` is an explicit unit direction vector in `z_dream` space (`unit_directions()`),
    usable both for interpretability and for directed REM sleep perturbations!
    """

    def __init__(self, d_dream=D_DREAM, d_global=D_GLOBAL, n_concepts=N_CONCEPTS):
        super().__init__()
        self.d_dream = int(d_dream)
        self.d_global = int(d_global)
        self.d_plastic = self.d_dream - self.d_global
        self.n_concepts = int(n_concepts)
        self.config = {"d_dream": self.d_dream, "d_global": self.d_global, "n_concepts": self.n_concepts}
        self.proj = nn.Linear(self.d_plastic, self.n_concepts)

    def forward(self, z_dream):
        """z_dream: (B, d_dream) -> (B, 4) linear concept predictions."""
        return self.proj(z_dream[:, self.d_global :])                              # (B, 4)

    def unit_directions(self):
        """Return (4, d_dream) unit vectors embedded in full `z_dream` space (0 on frozen anchor slice)."""
        dirs = torch.zeros(self.n_concepts, self.d_dream, device=self.proj.weight.device, dtype=self.proj.weight.dtype)
        dirs[:, self.d_global :] = F.normalize(self.proj.weight.detach(), dim=-1, eps=1e-6)
        return dirs                                                                # (4, d_dream)
