"""LGN-V1 Thalamocortical Spatial-Graph Sensory Encoder for Orbit Wars.

Translates the biological LGN-V1 visual circuit from a 2D pixel grid to a 2D
orbital spatial graph over planets (connected by Euclidean distance, direction,
sun clearance, and estimated fleet flight time):

  1. Driver-Modulator separation (`ThalamicGate`): raw per-planet features U^(t)
     pass through an untouched linear driver projection so exact ship counts and
     arrival bins are never blurred; top-down context applies multiplicative
     Softplus gain gating initialized near 1.0 (tonic passthrough).
  2. Segregated M / P / K streams:
       - M-branch (Macro/global): lightweight global graph attention over all
         real planets + global token; runs FIRST to capture map-wide momentum
         and sends a single-shot coarse-to-fine excitatory gain to the P-branch.
       - P-branch (Micro/local): local graph attention restricted to each
         planet's flight-time neighborhood N(i) with anisotropic directional
         edge bias, operating on LGN-gated fine drivers.
       - K-branch (Salience bypass): thin residual projection straight from
         untouched drivers into the cortical readout.
  3. TRN lateral inhibition: subtractive center-surround modulation
     (g_exc - lambda * g_inh) where g_inh is a distance-weighted neighbor
     average plus global mean surround, creating a tactical spotlight.
  4. Zero-overhead temporal feedback (V1 Layer 6) & Brainstem arousal:
     previous turn's cortical state H^(t-1) (aligned by planet ID so comet
     spawns/expiries never corrupt identity) feeds back into turn t's LGN gate
     and predicts turn t's dynamic features; prediction residuals trigger
     high-gain surprise bursts on unexpected tactical events.

Exposes both:
  - Streaming mode: `step(batch, prev_state)` and `forward_sequence(seq_batch)`
  - Drop-in single-frame mode: `forward(batch, token_mask=None) -> (z_local, z_global)`
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from functions.nn_utils import (
    FORECAST_FEATS,
    MAP_GRID,
    _mask_dynamic_features,
    _spatial_board_target,
    _vicreg_loss,
    mlp,
    pairwise_geometry,
)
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

# Default architecture hyperparameters
D_MODEL = 128
N_M_LAYERS = 2
N_P_LAYERS = 3
N_HEADS = 4
MLP_RATIO = 2
EDGE_FEATS = 5            # [dist, dx, dy, sun_clearance, est_flight_turns_norm]
DYN_FEATS = 15            # compact dynamic summary for Layer-6 1-step expectation
BRAINSTEM_DIM = 16
REF_FLEET_SPEED = 3.5     # typical combat fleet speed (board units/turn)
LOCAL_FLIGHT_TURNS = 12.0 # P-branch neighborhood radius in flight turns
TRN_SIGMA_TURNS = 8.0     # TRN Gaussian surround width in flight turns
TONIC_INIT_BIAS = math.log(math.e - 1.0)  # Softplus(TONIC_INIT_BIAS) == 1.0


def _stream_dims(d, n_heads):
    """Partition total width `d` into segregated (d_m, d_p, d_k) streams."""
    d_p = (d // 2 // n_heads) * n_heads
    d_m = ((3 * d) // 8 // n_heads) * n_heads
    d_k = d - d_p - d_m
    if d_p <= 0 or d_m <= 0 or d_k <= 0:
        raise ValueError(f"d={d} is too small to split cleanly into M/P/K with n_heads={n_heads}")
    return d_m, d_p, d_k


# -----------------------------------------------------------------------------
# Spatial graph & temporal planet-ID alignment
# -----------------------------------------------------------------------------

def build_spatial_graph(planets, pmask, local_turns=LOCAL_FLIGHT_TURNS, trn_sigma=TRN_SIGMA_TURNS):
    """Build geometric spatial graph from clean static planet columns (no dynamic leakage).

    Args:
        planets: (B, 44, 146) float32 planet tokens (only cols 0..1 and 7 are read)
        pmask:   (B, 44) bool True for real planets, False for padding

    Returns:
        edge_feats: (B, 44, 44, 5) float32 [dist, dx, dy, sun_clearance, est_turns_norm]
        local_mask: (B, 44, 44) bool       True if j is in i's flight-time neighborhood N(i)
        w_trn:      (B, 44, 44) float32    row-normalized distance-weighted neighbor kernel
    """
    B, N, _ = planets.shape
    device = planets.device
    m = pmask.bool()                                                               # (B, 44)
    valid_pair = m.unsqueeze(2) & m.unsqueeze(1)                                   # (B, 44, 44)
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)               # (1, 44, 44)

    # Zero padded planet rows before geometry so arbitrary pad values can never produce NaN/Inf.
    clean_planets = planets * m.unsqueeze(-1).to(planets.dtype)                    # (B, 44, 146)
    geom = pairwise_geometry(clean_planets)                                        # (B, 44, 44, 4)

    dist_board = geom[..., 0] * POSITION_SCALE                                     # (B, 44, 44)
    radii_board = clean_planets[:, :, 7] * RADIUS_SCALE                            # (B, 44)
    gap = (dist_board - radii_board.unsqueeze(2) - radii_board.unsqueeze(1)).clamp(min=0.0)
    est_turns = gap / REF_FLEET_SPEED                                              # (B, 44, 44)
    est_turns_norm = (est_turns / 30.0).clamp(max=2.0)                             # (B, 44, 44)

    edge_feats = torch.cat([geom, est_turns_norm.unsqueeze(-1)], dim=-1)           # (B, 44, 44, 5)
    edge_feats = edge_feats * valid_pair.unsqueeze(-1).to(edge_feats.dtype)        # (B, 44, 44, 5)

    # Local flight-time neighborhood N(i): real planets within `local_turns` (always include self).
    local_mask = (valid_pair & (est_turns <= local_turns)) | eye                   # (B, 44, 44)

    # TRN surround kernel: Gaussian over flight time among distinct real neighbors, row-normalized.
    nbr_mask = valid_pair & (~eye)                                                 # (B, 44, 44)
    raw_w = torch.exp(-0.5 * (est_turns / max(trn_sigma, 1e-3)).pow(2))            # (B, 44, 44)
    raw_w = raw_w * nbr_mask.to(raw_w.dtype)                                       # (B, 44, 44)
    denom = raw_w.sum(dim=-1, keepdim=True)                                        # (B, 44, 1)
    w_trn = torch.where(denom > 1e-6, raw_w / denom.clamp(min=1e-6), torch.zeros_like(raw_w))
    return edge_feats, local_mask, w_trn


def extract_dynamic_summary(planets):
    """Extract compact (B, 44, 15) dynamic tactical summary for Layer-6 predictive coding:
    [ships (1), owner_onehot (5), peak_incoming (4), near_incoming_1_to_3 (4), end_proj_ships (1)].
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


def align_prev_state(prev_h, prev_pids, prev_pmask, curr_pids, curr_pmask):
    """Align previous turn's per-planet cortical state `prev_h` to current planet slots.

    Uses exact planet-ID matching when `pids` are available so comet spawns and
    expirations never transfer feedback to a different entity. Falls back to
    positional alignment if `pids` are omitted.

    Returns:
        aligned_h: (B, 44, d) float
        has_prev:  (B, 44) bool   True for slots that existed on the previous turn
    """
    curr_m = curr_pmask.bool()                                                     # (B, 44)
    if prev_pids is not None and curr_pids is not None:
        # Match current slot i to previous slot j with identical non-negative planet ID.
        match = (
            (curr_pids.unsqueeze(2) == prev_pids.unsqueeze(1))
            & (curr_pids.unsqueeze(2) >= 0)
            & curr_m.unsqueeze(2)
            & prev_pmask.bool().unsqueeze(1)
        )                                                                          # (B, 44, 44)
        has_prev = match.any(dim=-1)                                               # (B, 44)
        aligned_h = torch.bmm(match.to(prev_h.dtype), prev_h)                      # (B, 44, d)
        return aligned_h, has_prev

    has_prev = curr_m & prev_pmask.bool()                                          # (B, 44)
    aligned_h = prev_h * has_prev.unsqueeze(-1).to(prev_h.dtype)                   # (B, 44, d)
    return aligned_h, has_prev


# -----------------------------------------------------------------------------
# Graph attention & Thalamic Gate building blocks
# -----------------------------------------------------------------------------

class GraphBlock(nn.Module):
    """Pre-norm spatial-graph attention block with anisotropic directional edge bias."""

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
        """x: (B, N, d), attn_bias: (B, H, N, N) float bias (-inf on masked edges)."""
        B, N, D = x.shape
        h = self.norm1(x)                                                          # (B, N, D)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)               # (B, N, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)                                                # each (B, N, H, Dh)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)          # each (B, H, N, Dh)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)         # (B, H, N, Dh)
        out = out.transpose(1, 2).contiguous().view(B, N, D)                       # (B, N, D)
        x = x + self.proj(out)                                                     # (B, N, D)
        return x + self.mlp(self.norm2(x))                                         # (B, N, D)


def _zero_last_linear(module):
    """Zero-initialize the final Linear layer so modulation starts at 0 (tonic gain = 1.0)."""
    last = module[-1] if isinstance(module, nn.Sequential) else module
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)


class ThalamicGate(nn.Module):
    """LGN multiplicative driver-modulator gate with TRN center-surround inhibition.

    Combines four biological inputs:
      1. Macro M-branch coarse-to-fine excitatory spotlight
      2. V1 Layer-6 top-down temporal feedback from H^(t-1)
      3. Predictive-coding surprise burst from Layer-6 prediction error
      4. Brainstem global arousal / tonic-vs-burst threshold shift
    And applies subtractive TRN inhibition over distance-weighted graph neighbors.
    """

    def __init__(self, d_total, d_m, d_p, brainstem_dim=BRAINSTEM_DIM):
        super().__init__()
        self.d_p = d_p

        # Layer-6 top-down predictor: H^(t-1) -> expected turn-t dynamic summary (15 feats)
        self.layer6_pred = mlp(d_total, d_p, DYN_FEATS)

        # Excitatory modulation projections (final layers zero-init for tonic-1.0 startup)
        self.m_to_gate = mlp(d_m, d_p, d_p)
        self.v1_to_gate = mlp(d_total, d_p, d_p)
        self.err_to_gate = mlp(2 * DYN_FEATS, d_p, d_p)

        # Brainstem arousal pathway: [global(20), g_macro(d_m), mean_surp(1), max_surp(1)]
        self.brainstem_mlp = mlp(GLOBAL_FEATS + d_m + 2, d_p, brainstem_dim)
        self.brainstem_to_gate = nn.Linear(brainstem_dim, d_p)

        # TRN subtractive inhibition strengths (learnable positive scalars)
        self.trn_lambda_local = nn.Parameter(torch.tensor(0.0))   # Softplus(0) ~= 0.69
        self.trn_lambda_global = nn.Parameter(torch.tensor(-1.0)) # Softplus(-1) ~= 0.31

        # Tonic baseline bias initialized so Softplus(tonic_bias) == 1.0
        self.tonic_bias = nn.Parameter(torch.full((d_p,), TONIC_INIT_BIAS))

        for mod in (self.m_to_gate, self.v1_to_gate, self.err_to_gate, self.brainstem_to_gate):
            _zero_last_linear(mod)

    def forward(self, drive_p, obs_dyn, h_macro, g_macro, glob, pmask, w_trn, h_prev=None, has_prev=None, token_mask=None):
        """Gate untouched driver `drive_p (B, 44, d_p)` -> (x_lgn, aux_dict)."""
        B, N, _ = drive_p.shape
        dtype = drive_p.dtype
        m = pmask.unsqueeze(-1).to(dtype)                                          # (B, 44, 1)

        # 1. Macro M-branch single-shot coarse-to-fine excitatory gain
        g_exc = self.m_to_gate(h_macro)                                            # (B, 44, d_p)

        # 2. V1 Layer-6 temporal feedback + predictive surprise burst
        pred_dyn = None
        surprise_mag = torch.zeros(B, N, 1, device=drive_p.device, dtype=dtype)    # (B, 44, 1)
        if h_prev is not None and has_prev is not None and has_prev.any():
            hp_mask = has_prev.unsqueeze(-1).to(dtype)                             # (B, 44, 1)
            pred_dyn = self.layer6_pred(h_prev) * hp_mask                          # (B, 44, 15)

            # Never emit a fake surprise spike on artificially masked pretraining slots.
            err_valid = has_prev & pmask
            if token_mask is not None:
                err_valid = err_valid & (~token_mask)
            ev = err_valid.unsqueeze(-1).to(dtype)                                 # (B, 44, 1)
            err = (obs_dyn.to(dtype) - pred_dyn) * ev                              # (B, 44, 15)
            surprise_mag = err.abs().mean(dim=-1, keepdim=True)                    # (B, 44, 1)

            g_exc = g_exc + self.v1_to_gate(h_prev) * hp_mask
            g_exc = g_exc + self.err_to_gate(torch.cat([err, err.abs()], dim=-1)) * ev

        g_exc = g_exc * m                                                          # (B, 44, d_p)

        # 3. TRN lateral inhibition: distance-weighted neighbor surround + global mean surround
        g_inh_local = torch.bmm(w_trn.to(dtype), g_exc)                            # (B, 44, d_p)
        n_real = m.sum(dim=1, keepdim=True).clamp(min=1.0)                         # (B, 1, 1)
        g_inh_global = g_exc.sum(dim=1, keepdim=True) / n_real                     # (B, 1, d_p)
        lam_local = F.softplus(self.trn_lambda_local).to(dtype)
        lam_global = F.softplus(self.trn_lambda_global).to(dtype)
        g_inh = (lam_local * g_inh_local + lam_global * g_inh_global) * m          # (B, 44, d_p)

        # 4. Brainstem arousal / tonic-vs-burst mode shift
        mean_surp = surprise_mag.sum(dim=1) / n_real.squeeze(-1)                   # (B, 1)
        max_surp = surprise_mag.masked_fill(~pmask.unsqueeze(-1), 0.0).max(dim=1).values  # (B, 1)
        z_state = self.brainstem_mlp(torch.cat([glob.to(dtype), g_macro, mean_surp, max_surp], dim=-1))
        g_brainstem = self.brainstem_to_gate(z_state).unsqueeze(1)                 # (B, 1, d_p)

        # 5. Multiplicative LGN relay (Softplus around tonic_bias ~= 1.0)
        mod = (g_exc - g_inh + g_brainstem) * m                                    # (B, 44, d_p)
        gain = F.softplus(self.tonic_bias.to(dtype) + mod) * m                     # (B, 44, d_p)
        x_lgn = gain * drive_p                                                     # (B, 44, d_p)

        return x_lgn, {
            "mod": mod,
            "gain": gain,
            "pred_dyn": pred_dyn,
            "surprise": surprise_mag,
        }


# -----------------------------------------------------------------------------
# Main LGN-V1 Spatial-Graph Encoder
# -----------------------------------------------------------------------------

class LGNV1GraphEncoder(nn.Module):
    """Streaming LGN-V1 spatial-graph encoder producing `z_local (B, 44, d)` and `z_global (B, d)`."""

    def __init__(
        self,
        d=D_MODEL,
        n_m_layers=N_M_LAYERS,
        n_p_layers=N_P_LAYERS,
        n_heads=N_HEADS,
        mlp_ratio=MLP_RATIO,
        local_turns=LOCAL_FLIGHT_TURNS,
        trn_sigma=TRN_SIGMA_TURNS,
    ):
        super().__init__()
        d_m, d_p, d_k = _stream_dims(d, n_heads)
        self.d = d
        self.d_m, self.d_p, self.d_k = d_m, d_p, d_k
        self.n_heads = n_heads
        self.local_turns = float(local_turns)
        self.trn_sigma = float(trn_sigma)
        self.config = {
            "d": d,
            "n_m_layers": n_m_layers,
            "n_p_layers": n_p_layers,
            "n_heads": n_heads,
            "mlp_ratio": mlp_ratio,
            "local_turns": self.local_turns,
            "trn_sigma": self.trn_sigma,
        }

        # Untouched per-planet sensory drivers (1:1 per planet, no cross-planet mixing)
        self.drive_m = mlp(PLANET_FEATS, d_m, d_m)
        self.drive_p = nn.Linear(PLANET_FEATS, d_p)     # pure linear driver preserves exact math
        self.drive_k = nn.Linear(PLANET_FEATS, d_k)     # thin koniocellular salience bypass
        self.mask_embed_m = nn.Parameter(0.02 * torch.randn(d_m))
        self.mask_embed_p = nn.Parameter(0.02 * torch.randn(d_p))
        self.mask_embed_k = nn.Parameter(0.02 * torch.randn(d_k))

        # Magnocellular (M) branch: fast global macro graph attention
        self.global_proj = mlp(GLOBAL_FEATS, d_m, d_m)
        self.m_edge_mlp = mlp(EDGE_FEATS, 16, n_heads)
        self.m_blocks = nn.ModuleList(GraphBlock(d_m, n_heads, mlp_ratio) for _ in range(n_m_layers))
        self.m_norm = nn.LayerNorm(d_m)

        # Thalamic Gate (LGN + TRN + Layer-6 feedback + Brainstem)
        self.thalamic_gate = ThalamicGate(d_total=d, d_m=d_m, d_p=d_p)

        # Parvocellular (P) branch: local flight-time graph attention with directional edge bias
        self.p_edge_mlp = mlp(EDGE_FEATS, 16, n_heads)
        self.p_blocks = nn.ModuleList(GraphBlock(d_p, n_heads, mlp_ratio) for _ in range(n_p_layers))
        self.p_norm = nn.LayerNorm(d_p)

        # Koniocellular (K) bypass norm + cortical readout fusion
        self.k_norm = nn.LayerNorm(d_k)
        self.out_fuse = mlp(d, d, d)
        self.out_norm = nn.LayerNorm(d)
        self.global_pool = nn.Sequential(nn.Linear(d_m + 2 * d, d), nn.LayerNorm(d))

    def step(self, batch, prev_state=None, token_mask=None):
        """Run one thalamocortical step, optionally conditioned on `prev_state` from turn t-1.

        Args:
            batch:      dict with `planets (B, 44, 146)`, `pmask (B, 44)`, `global (B, 20)`,
                        and optional `pids (B, 44) int` for exact comet-safe temporal alignment.
            prev_state: optional dict `{"h": (B, 44, d), "pids": (B, 44), "pmask": (B, 44)}`.
            token_mask: optional `(B, 44)` bool masking dynamic tactical features for pretraining.

        Returns:
            z_local:    (B, 44, d) per-planet cortical embeddings (zeros on padding)
            z_global:   (B, d)     LayerNorm'd global cortical representation
            next_state: dict to pass as `prev_state` on turn t+1
            aux:        dict with gate/surprise/Layer-6 tensors for losses and diagnostics
        """
        planets_raw = batch["planets"].float()                                     # (B, 44, 146)
        pmask = batch["pmask"].bool()                                              # (B, 44)
        glob = batch["global"].float()                                             # (B, 20)
        pids = batch.get("pids")
        B, N, _ = planets_raw.shape
        m = pmask.unsqueeze(-1).to(planets_raw.dtype)                              # (B, 44, 1)

        # 1. Clean spatial graph from unmasked geometry (no dynamic feature leakage)
        planets_clean = planets_raw * m                                            # (B, 44, 146)
        edge_feats, local_mask, w_trn = build_spatial_graph(
            planets_clean, pmask, local_turns=self.local_turns, trn_sigma=self.trn_sigma
        )
        obs_dyn_true = extract_dynamic_summary(planets_clean)                      # (B, 44, 15)

        if token_mask is not None:
            token_mask = token_mask.bool() & pmask                                 # (B, 44)
            planets_in = _mask_dynamic_features(planets_clean, token_mask)         # (B, 44, 146)
            obs_dyn_in = extract_dynamic_summary(planets_in)                       # (B, 44, 15)
        else:
            planets_in = planets_clean
            obs_dyn_in = obs_dyn_true

        # 2. Untouched retinal drivers for M / P / K streams
        drive_m = self.drive_m(planets_in)                                         # (B, 44, d_m)
        drive_p = self.drive_p(planets_in)                                         # (B, 44, d_p)
        drive_k = self.drive_k(planets_in)                                         # (B, 44, d_k)
        if token_mask is not None:
            tm = token_mask.unsqueeze(-1).to(drive_m.dtype)                        # (B, 44, 1)
            drive_m = drive_m + tm * self.mask_embed_m
            drive_p = drive_p + tm * self.mask_embed_p
            drive_k = drive_k + tm * self.mask_embed_k
        m_d = pmask.unsqueeze(-1).to(drive_m.dtype)                                # (B, 44, 1)
        drive_m, drive_p, drive_k = drive_m * m_d, drive_p * m_d, drive_k * m_d

        # 3. Magnocellular (M) branch: runs FIRST on full global graph + global token
        m_pair_bias = self.m_edge_mlp(edge_feats).permute(0, 3, 1, 2)              # (B, H, 44, 44)
        m_bias = torch.zeros(B, self.n_heads, N + 1, N + 1, device=planets_raw.device, dtype=m_pair_bias.dtype)
        m_bias[:, :, 1:, 1:] = m_pair_bias
        key_pad = torch.cat([torch.zeros_like(pmask[:, :1]), ~pmask], dim=1)       # (B, 45)
        m_bias = m_bias.masked_fill(key_pad[:, None, None, :], float("-inf"))      # (B, H, 45, 45)

        g_tok = self.global_proj(glob).unsqueeze(1)                                # (B, 1, d_m)
        x_m = torch.cat([g_tok, drive_m], dim=1)                                   # (B, 45, d_m)
        for block in self.m_blocks:
            x_m = block(x_m, m_bias)                                               # (B, 45, d_m)
        x_m = self.m_norm(x_m)                                                     # (B, 45, d_m)
        g_macro = x_m[:, 0]                                                        # (B, d_m)
        h_macro = x_m[:, 1:] * m_d                                                 # (B, 44, d_m)

        # 4. Align previous turn's cortical state H^(t-1) by planet ID
        h_prev, has_prev = None, None
        if prev_state is not None:
            h_prev, has_prev = align_prev_state(
                prev_state["h"], prev_state.get("pids"), prev_state["pmask"], pids, pmask
            )

        # 5. Thalamic Gate (LGN relay + TRN lateral inhibition + Layer-6 + Brainstem)
        x_lgn, gate_aux = self.thalamic_gate(
            drive_p=drive_p,
            obs_dyn=obs_dyn_in,
            h_macro=h_macro,
            g_macro=g_macro,
            glob=glob,
            pmask=pmask,
            w_trn=w_trn,
            h_prev=h_prev,
            has_prev=has_prev,
            token_mask=token_mask,
        )                                                                          # (B, 44, d_p)

        # 6. Parvocellular (P) branch: local flight-time neighborhood graph attention
        p_bias = self.p_edge_mlp(edge_feats).permute(0, 3, 1, 2)                   # (B, H, 44, 44)
        p_bias = p_bias.masked_fill(~local_mask.unsqueeze(1), float("-inf"))       # (B, H, 44, 44)
        x_p = x_lgn                                                                # (B, 44, d_p)
        for block in self.p_blocks:
            x_p = block(x_p, p_bias)                                               # (B, 44, d_p)
        h_micro = self.p_norm(x_p) * m_d                                           # (B, 44, d_p)

        # 7. Koniocellular (K) bypass & segregated cortical readout
        h_k = self.k_norm(drive_k) * m_d                                           # (B, 44, d_k)
        h_cat = torch.cat([h_macro, h_micro, h_k], dim=-1)                         # (B, 44, d)
        z_local = self.out_norm(h_cat + self.out_fuse(h_cat)) * m_d                # (B, 44, d)

        # Global cortical readout: macro gist + uniform mean + LGN-spotlight weighted mean
        planet_mean = z_local.sum(dim=1) / m_d.sum(dim=1).clamp(min=1.0)           # (B, d)
        salience_w = gate_aux["gain"].mean(dim=-1, keepdim=True) * m_d             # (B, 44, 1)
        salience_pool = (z_local * salience_w).sum(dim=1) / salience_w.sum(dim=1).clamp(min=1e-6)
        z_global = self.global_pool(torch.cat([g_macro, planet_mean, salience_pool], dim=-1))

        next_state = {"h": z_local, "pids": pids, "pmask": pmask}
        aux = {
            "mod": gate_aux["mod"],
            "gain": gate_aux["gain"],
            "pred_dyn": gate_aux["pred_dyn"],
            "obs_dyn_true": obs_dyn_true,
            "has_prev": has_prev,
            "surprise": gate_aux["surprise"],
        }
        return z_local, z_global, next_state, aux

    def forward(self, batch, token_mask=None):
        """Drop-in single-frame interface matching `StateEncoder`: returns `(z_local, z_global)`."""
        z_local, z_global, _, _ = self.step(batch, prev_state=None, token_mask=token_mask)
        return z_local, z_global

    def forward_sequence(self, seq_batch, token_masks=None, prev_state=None):
        """Unroll closed-loop LGN-V1 feedback across a window of `T` consecutive turns.

        Args:
            seq_batch: dict with leading time dim `T`:
                       `planets (B, T, 44, 146)`, `pmask (B, T, 44)`, `global (B, T, 20)`,
                       optional `pids (B, T, 44)`.
            token_masks: optional `(B, T, 44)` bool dynamic-feature mask per step.

        Returns:
            z_locals:   (B, T, 44, d)
            z_globals:  (B, T, d)
            last_state: final temporal state dict
            aux_list:   list of per-step aux dicts (length T)
        """
        T = seq_batch["planets"].size(1)
        state = prev_state
        z_locals, z_globals, aux_list = [], [], []
        has_pids = "pids" in seq_batch and seq_batch["pids"] is not None

        for t in range(T):
            step_batch = {
                "planets": seq_batch["planets"][:, t],
                "pmask": seq_batch["pmask"][:, t],
                "global": seq_batch["global"][:, t],
                "pids": seq_batch["pids"][:, t] if has_pids else None,
            }
            tm = token_masks[:, t] if token_masks is not None else None
            z_l, z_g, state, aux = self.step(step_batch, prev_state=state, token_mask=tm)
            z_locals.append(z_l)
            z_globals.append(z_g)
            aux_list.append(aux)

        return torch.stack(z_locals, dim=1), torch.stack(z_globals, dim=1), state, aux_list


# -----------------------------------------------------------------------------
# Multi-task temporal pretrainer (anti-collapse + Layer-6 + L1 gate sparsity)
# -----------------------------------------------------------------------------

class LGNV1Pretrainer(nn.Module):
    """Temporal multi-task pretrainer for `LGNV1GraphEncoder`.

    Combines the anti-collapse sensory losses from `encoder.py` with the two
    biological objectives from the LGN-V1 blueprint:
      - Layer-6 1-step dynamic prediction MSE (trains top-down expectations so
        prediction residuals fire selectively on genuine tactical surprises)
      - Small L1 sparsity penalty on thalamic modulation (gently encourages
        suppressing quiet background planets without early-training blindness)
    """

    def __init__(self, encoder, mask_ratio=0.20, mod_l1_weight=0.05, layer6_weight=2.0):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.mod_l1_weight = mod_l1_weight
        self.layer6_weight = layer6_weight
        d = encoder.d

        # 1. Masked tactical reconstruction heads (read z_local on masked planets)
        self.owner_head = nn.Linear(d, N_CLASSES)
        self.ships_head = nn.Linear(d, 1)
        self.forecast_head = mlp(d, d, FORECAST_FEATS)

        # 2. Unmasked perceptual fidelity head (keeps x, y, vx, vy, ships + 4 peak incoming sharp)
        self.fidelity_head = nn.Linear(d, 9)

        # 3. Rich multi-dimensional global heads (prevent z_global rank collapse)
        self.global_recon_head = mlp(d, d, GLOBAL_FEATS)
        self.board_map_head = mlp(d, 2 * d, 2 * N_PLAYER_CLASSES * MAP_GRID * MAP_GRID)

        # 4. Auxiliary game outcome heads
        self.win_head = nn.Linear(d, 1)
        self.share_head = nn.Linear(d, 1)

        # 5. Auxiliary per-planet behavior cloning heads
        self.bc_launch_head = nn.Linear(d, 1)
        self.bc_frac_head = nn.Linear(d, 1)

    def sample_mask(self, pmask):
        """Randomly mask `mask_ratio` of real planets across `(B, ... , 44)`."""
        mask = (torch.rand_like(pmask, dtype=torch.float32) < self.mask_ratio) & pmask
        if not mask.any() and pmask.any():
            flat_p = pmask.reshape(-1, pmask.size(-1))
            flat_m = mask.reshape(-1, mask.size(-1))
            first_real = flat_p.float().argmax(dim=1)
            flat_m[torch.arange(flat_p.size(0), device=pmask.device), first_real] = True
            mask = flat_m.view_as(pmask)
        return mask

    def forward(self, seq_batch, token_masks=None):
        """Run closed-loop temporal encoding + all pretraining objectives.

        Accepts either sequential `(B, T, 44, 146)` windows (preferred) or single
        `(B, 44, 146)` batches (automatically unsqueezed to `T = 1`).
        """
        if seq_batch["planets"].ndim == 3:
            seq_batch = {k: v.unsqueeze(1) if torch.is_tensor(v) else v for k, v in seq_batch.items()}
            if token_masks is not None and token_masks.ndim == 2:
                token_masks = token_masks.unsqueeze(1)

        pmask = seq_batch["pmask"].bool()                                          # (B, T, 44)
        if token_masks is None:
            token_masks = self.sample_mask(pmask)                                  # (B, T, 44)

        z_locals, z_globals, _, aux_list = self.encoder.forward_sequence(seq_batch, token_masks=token_masks)
        B, T, N, D = z_locals.shape
        zero = z_globals.sum() * 0.0

        # Flatten (B, T, ...) -> (BT, ...) for vectorized per-frame anti-collapse losses
        BT = B * T
        z_l = z_locals.reshape(BT, N, D)                                           # (BT, 44, d)
        z_g = z_globals.reshape(BT, D)                                             # (BT, d)
        planets = seq_batch["planets"].float().reshape(BT, N, PLANET_FEATS)        # (BT, 44, 146)
        pm = pmask.reshape(BT, N)                                                  # (BT, 44)
        tm = (token_masks.bool() & pmask).reshape(BT, N)                           # (BT, 44)
        glob = seq_batch["global"].float().reshape(BT, GLOBAL_FEATS)               # (BT, 20)

        # 1. Masked tactical reconstruction (10x weight on sparse non-zero incoming spikes)
        if tm.any():
            z_m = z_l[tm]                                                          # (M, d)
            p_m = planets[tm]                                                      # (M, 146)
            true_owner = p_m[:, COL_OWNER_START:COL_OWNER_END].argmax(dim=-1)
            owner_loss = F.cross_entropy(self.owner_head(z_m).float(), true_owner)
            ships_loss = F.mse_loss(self.ships_head(z_m).squeeze(-1).float(), p_m[:, COL_SHIPS])

            fc_pred = self.forecast_head(z_m).float()                              # (M, 130)
            fc_true = p_m[:, COL_FORECAST_START:]                                  # (M, 130)
            inc_t = fc_true[:, :INCOMING_FEATS]
            inc_w = 1.0 + 10.0 * (inc_t > 0).float()
            inc_loss = ((fc_pred[:, :INCOMING_FEATS] - inc_t).pow(2) * inc_w).mean()
            proj_loss = F.mse_loss(fc_pred[:, INCOMING_FEATS:], fc_true[:, INCOMING_FEATS:])
            forecast_loss = inc_loss + proj_loss
        else:
            owner_loss = ships_loss = forecast_loss = zero

        # 2. Unmasked perceptual fidelity
        unmasked = pm & ~tm
        if unmasked.any():
            p_u = planets[unmasked]                                                # (U, 146)
            inc_u = p_u[:, COL_FORECAST_START : COL_FORECAST_START + INCOMING_FEATS].view(-1, 13, 4)
            inc_peak = inc_u.max(dim=1).values                                     # (U, 4)
            fid_target = torch.cat([p_u[:, :4], p_u[:, COL_SHIPS : COL_SHIPS + 1], inc_peak], dim=-1)
            fid_loss = F.mse_loss(self.fidelity_head(z_l[unmasked]).float(), fid_target)
        else:
            fid_loss = zero

        # 3. Global richness + 4x4 spatial map + VICReg anti-collapse
        glob_loss = F.mse_loss(self.global_recon_head(z_g).float(), glob)
        map_target = _spatial_board_target(planets, pm)                            # (BT, 128)
        map_loss = F.mse_loss(self.board_map_head(z_g).float(), map_target)
        reg_loss = _vicreg_loss(z_g.float())

        # 4. Auxiliary game outcomes
        win = seq_batch["win"].float().reshape(BT)
        share = seq_batch["future_share"].float().reshape(BT)
        win_loss = F.binary_cross_entropy_with_logits(self.win_head(z_g).squeeze(-1).float(), win)
        share_loss = F.mse_loss(torch.sigmoid(self.share_head(z_g).squeeze(-1).float()), share)

        # 5. Auxiliary behavior cloning on unmasked owned planets
        owned = seq_batch["owned_mask"].bool().reshape(BT, N)
        bc_mask = owned & ~tm
        if bc_mask.any():
            z_bc = z_l[bc_mask]
            launched = seq_batch["launched"].float().reshape(BT, N)[bc_mask]
            bc_launch_loss = F.binary_cross_entropy_with_logits(self.bc_launch_head(z_bc).squeeze(-1).float(), launched)
            sent = launched > 0.5
            if sent.any():
                pred_frac = torch.sigmoid(self.bc_frac_head(z_bc[sent]).squeeze(-1).float())
                bc_frac_loss = F.mse_loss(pred_frac, seq_batch["launch_frac"].float().reshape(BT, N)[bc_mask][sent])
            else:
                bc_frac_loss = zero
        else:
            bc_launch_loss = bc_frac_loss = zero

        # 6. LGN-V1 Layer-6 next-turn dynamic expectation MSE (for t >= 1)
        l6_losses = []
        for t in range(T):
            aux = aux_list[t]
            if aux["pred_dyn"] is not None and aux["has_prev"] is not None and aux["has_prev"].any():
                hp = aux["has_prev"]                                               # (B, 44)
                l6_losses.append(F.mse_loss(aux["pred_dyn"][hp].float(), aux["obs_dyn_true"][hp].float()))
        layer6_loss = torch.stack(l6_losses).mean() if l6_losses else zero

        # 7. Small L1 sparsity penalty on thalamic modulation (PDF p. 14)
        mods = torch.stack([a["mod"] for a in aux_list], dim=1)                    # (B, T, 44, d_p)
        gains = torch.stack([a["gain"] for a in aux_list], dim=1)                  # (B, T, 44, d_p)
        surps = torch.stack([a["surprise"] for a in aux_list], dim=1)              # (B, T, 44, 1)
        if pmask.any():
            mod_l1 = mods[pmask].abs().float().mean()
            real_gains = gains[pmask].float()
            gain_mean = real_gains.mean().item()
            gain_std = real_gains.std(unbiased=False).item()
            surp_mean = surps[pmask].float().mean().item()
        else:
            mod_l1 = zero
            gain_mean = gain_std = surp_mean = 0.0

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
            + self.layer6_weight * layer6_loss
            + self.mod_l1_weight * mod_l1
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
            "l6": layer6_loss.item(),
            "mod_l1": mod_l1.item(),
            "g_mean": gain_mean,
            "g_std": gain_std,
            "surp": surp_mean,
        }
        return total, parts


def load_graph_encoder(path, device="cpu"):
    """Load a pretrained `LGNV1GraphEncoder` saved by `train_graph_encoder.py`."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    encoder = LGNV1GraphEncoder(**ckpt["config"]).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()
    return encoder
