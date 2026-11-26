import torch
import contextlib

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}  # shape: same shapes as dataset.collate: planets [B, 44, 146], pmask [B, 44], global [B, 20], win [B], future_share [B], grid_future [B, 4, 4, 4], grid_now [B, 4, 4, 4]


def autocast(device, precision):
    """Context for the forward pass: bfloat16 autocast on a GPU, otherwise nothing."""
    if precision == "bf16" and device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def fixed_validation_set(workers, batch_size):
    """A list of batches from the validation games, drawn once so every evaluation uses the same samples."""
    data = ForecastDataset(REPLAYS, "validation", seed=1)
    loader = DataLoader(data, batch_size=batch_size, collate_fn=collate, num_workers=workers)
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) == VALIDATION_BATCHES:
            return batches

@torch.no_grad()
def evaluate(model, batches, device, precision):
    """Mean (model KL, baseline KL) over the validation batches."""
    model.eval()
    model_kl = base_kl = 0.0
    for batch in batches:
        batch = to_device(batch, device)  # shape: planets [B, 44, 146], pmask [B, 44], global [B, 20], ..., grid_future [B, 4, 4, 4], grid_now [B, 4, 4, 4]
        with autocast(device, precision):
            logits = model(batch)  # shape: [B, 64]
        model_kl += grid_kl(logits, batch["grid_future"]).item()  # shape: grid_kl gives [] (scalar)
        base_kl += baseline_kl(batch["grid_now"], batch["grid_future"]).item()  # shape: baseline_kl gives [] (scalar)
    model.train()
    return model_kl / len(batches), base_kl / len(batches)