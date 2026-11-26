"""Train the encoder-decoder (grid_model.py) to predict the coarse ship distribution.

    .venv\\Scripts\\python train_grid.py                       # defaults below
    .venv\\Scripts\\python train_grid.py --steps 500 --workers 4
    .venv\\Scripts\\python train_grid.py --resume checkpoints/grid.pt
    .venv\\Scripts\\python train_grid.py --precision fp32           # turn off mixed precision

Every EVAL_EVERY steps it prints the training loss (averaged since the last print),
the loss on a fixed validation set, and the "nothing changes" baseline on that same
set. All losses are KL divergences: lower is better, 0 is perfect. The model is
saved to --out after every evaluation.

Precision (--precision): on a GPU the forward pass runs in bfloat16 by default
(torch.autocast; weights, optimizer and losses stay float32), and the float32
matrix multiplies that remain use TF32. Both are much faster for a larger model on
an RTX 40xx and need no loss scaling. "fp32" turns both off.
"""

import contextlib

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import ForecastDataset, collate
from grid_model import GridModel, baseline_kl, grid_kl

ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "replay_memory"

STEPS = 5000
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
WORKERS = 8               # processes building samples (that, not the GPU, is the slow part)
EVAL_EVERY = 200          # steps between validation passes
VALIDATION_BATCHES = 20   # fixed validation set: 20 x 256 samples, drawn once at the start
PRECISION = "bf16"        # "bf16" (mixed precision) or "fp32"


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "grid.pt"))
    ap.add_argument("--resume", help="checkpoint to start from")
    ap.add_argument("--precision", choices=("bf16", "fp32"), default=PRECISION)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.precision == "bf16":
        torch.set_float32_matmul_precision("high")   # TF32 for the float32 matmuls left
    model = GridModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GridModel with {n_params:,} parameters on {device} ({args.precision})")

    print(f"Drawing {VALIDATION_BATCHES} validation batches...")
    val_batches = fixed_validation_set(args.workers, args.batch_size)

    train = DataLoader(ForecastDataset(REPLAYS, "train", seed=start_step), batch_size=args.batch_size,
                       collate_fn=collate, num_workers=args.workers, pin_memory=device == "cuda")
    print("Loading the game pools (the first batch takes a while)...")

    running, count, started = 0.0, 0, time.time()
    for step, batch in enumerate(train, start=start_step + 1):
        batch = to_device(batch, device)  # shape: planets [B, 44, 146], pmask [B, 44], global [B, 20], ..., grid_future [B, 4, 4, 4], grid_now [B, 4, 4, 4]
        with autocast(device, args.precision):
            logits = model(batch)  # shape: [B, 64]
        loss = grid_kl(logits, batch["grid_future"])     # in float32; shape: [] (scalar)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running, count = running + loss.item(), count + 1

        if step % EVAL_EVERY == 0 or step == args.steps:
            val, base = evaluate(model, val_batches, device, args.precision)
            rate = count * args.batch_size / (time.time() - started)
            print(f"step {step:6d}  train {running / count:.4f}  val {val:.4f}  "
                  f"(baseline {base:.4f})  {rate:.0f} samples/s", flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, args.out)
            running, count, started = 0.0, 0, time.time()
        if step >= args.steps:
            break
    print(f"Saved {args.out}")


if __name__ == "__main__":   # needed on Windows: DataLoader workers re-import this file
    main()
