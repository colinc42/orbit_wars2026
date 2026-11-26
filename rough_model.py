import contextlib

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from AI_stuff.dataset import ForecastDataset, collate
from Encoder import StateEncoder

ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "replay_memory"

STEPS = 5000
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
WORKERS = 8               # processes building samples (that, not the GPU, is the slow part)
EVAL_EVERY = 200          # steps between validation passes
VALIDATION_BATCHES = 20   # fixed validation set: 20 x 256 samples, drawn once at the start
PRECISION = "bf16"        # "bf16" (mixed precision) or "fp32"

from AI_stuff.features import GLOBAL_FEATS, N_SLOTS, PLANET_FEATS

B = 64
n_planets = torch.randint(1, N_SLOTS + 1, (B,))                  # shape: [64], real planets per sample (1..44)
pmask = torch.arange(N_SLOTS) < n_planets[:, None]               # shape: [64, 44] bool, True for the first n slots
planets = torch.randn(B, N_SLOTS, PLANET_FEATS) * pmask[..., None]  # shape: [64, 44, 146], zeros in padded slots
test = {
    "planets": planets,                                          # shape: [64, 44, 146]
    "pmask": pmask,                                              # shape: [64, 44] bool
    "global": torch.randn(B, GLOBAL_FEATS),                      # shape: [64, 20]
}
senses = StateEncoder(64, 2, 8)

print(senses(test))  # shape: {z [64, 64], win_logit [64], share [64]}


