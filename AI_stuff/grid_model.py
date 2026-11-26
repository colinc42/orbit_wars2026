"""Encoder-decoder: game state -> z -> coarse-grained ship distribution.

    batch --StateEncoder.encode--> z [B, d] --GridDecoder--> logits [B, 4 * N * N]

The decoder predicts where everyone's ships will be GRID_AHEAD turns later
(dataset.ship_distribution): a probability for every (owner class, grid cell),
summing to 1 over all of them. The loss is the KL divergence from the true
distribution to the predicted one: 0 for a perfect prediction.

    model = GridModel()
    logits = model(batch)                       # batch from dataset.collate
    loss = grid_kl(logits, batch["grid_future"])
"""

import torch
from torch import nn
from torch.nn import functional as F

from dataset import GRID_N
from Encoder import StateEncoder, mlp
from features import N_PLAYER_CLASSES

D_MODEL = 64        # small on purpose: a starting point to grow from
N_LAYERS = 2
N_HEADS = 4
DECODER_HIDDEN = 128
GRID_CELLS = N_PLAYER_CLASSES * GRID_N * GRID_N   # 64 outputs


class GridDecoder(nn.Module):
    """z [B, d] -> logits [B, GRID_CELLS], one per (owner class, row, col)."""

    def __init__(self, d=D_MODEL, hidden=DECODER_HIDDEN):
        super().__init__()
        self.net = mlp(d, hidden, GRID_CELLS)

    def forward(self, z):
        return self.net(z)  # shape: [B, GRID_CELLS] = [B, 64]


class GridModel(nn.Module):
    def __init__(self, d=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS):
        super().__init__()
        self.encoder = StateEncoder(d=d, n_layers=n_layers, n_heads=n_heads)
        self.decoder = GridDecoder(d)

    def forward(self, batch):
        """Returns logits [B, GRID_CELLS]. softmax(logits) is the predicted distribution."""
        return self.decoder(self.encoder.encode(batch))  # shape: [B, GRID_CELLS] = [B, 64]


def kl_divergence(target, log_pred):
    """KL(target || pred) per sample. target, log_pred: [B, K]. Returns [B]."""
    target_log = torch.log(target.clamp(min=1e-12))  # shape: [B, K]
    return (target * (target_log - log_pred)).sum(-1)  # shape: [B]


def grid_kl(logits, grid):
    """Mean KL divergence between true grids [B, 4, N, N] and predicted logits [B, GRID_CELLS]."""
    return kl_divergence(grid.flatten(1).float(), F.log_softmax(logits.float(), dim=-1)).mean()  # shape: grid.flatten(1) [B, 64], log_softmax [B, 64]; returns [] (scalar)


def baseline_kl(grid_now, grid_future, eps=1e-3):
    """"Nothing changes" baseline: predict the current grid (smoothed by eps so empty cells
    don't give infinite loss). A model has learned something once it beats this."""
    pred = grid_now.flatten(1) + eps  # shape: [B, 64]
    pred = pred / pred.sum(-1, keepdim=True)  # shape: [B, 64]
    return kl_divergence(grid_future.flatten(1), torch.log(pred)).mean()  # shape: [] (scalar)
