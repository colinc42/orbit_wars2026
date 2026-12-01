"""Pretrain the Sensory Cortex (`StateEncoder`) on replay_memory/.

    .venv\\Scripts\\python train_encoder.py
    .venv\\Scripts\\python train_encoder.py --steps 12000 --batch-size 256 --workers 8
    .venv\\Scripts\\python train_encoder.py --resume checkpoints/encoder.pt

Saves checkpoints to `checkpoints/encoder.pt` (load later with `encoder.load_encoder`).
"""

import argparse
import contextlib
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from functions.dataset import ForecastDataset, collate
from encoder import D_MODEL, MLP_RATIO, N_HEADS, N_LAYERS, EncoderPretrainer, StateEncoder

ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "replay_memory"
DEFAULT_OUT = ROOT / "checkpoints" / "encoder.pt"

STEPS = 12000
BATCH_SIZE = 256
LEARNING_RATE = 5e-4
WARMUP_STEPS = 250
WORKERS = 4
PRINT_EVERY = 100
EVAL_EVERY = 500
SAVE_EVERY = 2000
VAL_BATCHES = 10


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


def make_loader(replays, split, batch_size, workers, seed, pin_memory):
    ds = ForecastDataset(replays, split, seed=seed)
    return DataLoader(ds, batch_size=batch_size, collate_fn=collate, num_workers=workers, pin_memory=pin_memory)


def fixed_validation_batches(replays, batch_size):
    loader = iter(make_loader(replays, "validation", batch_size, workers=0, seed=1, pin_memory=False))
    return [next(loader) for _ in range(VAL_BATCHES)]


@torch.no_grad()
def evaluate(pretrainer, batches, device, precision):
    pretrainer.eval()
    gen = torch.Generator(device=device).manual_seed(0)
    total_loss = 0.0
    sums = {}
    for batch in batches:
        batch = to_device(batch, device)
        pmask = batch["pmask"].bool()
        mask = (torch.rand(pmask.shape, generator=gen, device=device) < pretrainer.mask_ratio) & pmask
        with autocast(device, precision):
            loss, parts = pretrainer(batch, token_mask=mask)
        total_loss += loss.item()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
    pretrainer.train()
    n = len(batches)
    return total_loss / n, {k: v / n for k, v in sums.items()}


def save_checkpoint(path, pretrainer, optimizer, step):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": pretrainer.encoder.config,
            "encoder": pretrainer.encoder.state_dict(),
            "pretrainer": pretrainer.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
        },
        path,
    )
    print(f"saved checkpoint to {path} (step {step})", flush=True)


def fmt_parts(parts):
    return "  ".join(f"{k} {v:.3f}" for k, v in parts.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replays", default=str(REPLAYS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--resume", help="checkpoint to resume from")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--d", type=int, default=D_MODEL)
    ap.add_argument("--layers", type=int, default=N_LAYERS)
    ap.add_argument("--heads", type=int, default=N_HEADS)
    ap.add_argument("--mask-ratio", type=float, default=0.20)
    ap.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = default_precision(device) if args.precision == "auto" else args.precision
    if precision == "bf16" and device == "cuda":
        torch.set_float32_matmul_precision("high")

    config = {"d": args.d, "n_layers": args.layers, "n_heads": args.heads, "mlp_ratio": MLP_RATIO}
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        config = ckpt["config"]

    encoder = StateEncoder(**config)
    pretrainer = EncoderPretrainer(encoder, mask_ratio=args.mask_ratio).to(device)
    optimizer = torch.optim.AdamW(pretrainer.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.resume:
        pretrainer.load_state_dict(ckpt["pretrainer"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]

    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"StateEncoder ({n_params:,} params, {config}) on {device} ({precision})", flush=True)

    print(f"Drawing {VAL_BATCHES} validation batches...", flush=True)
    val_batches = fixed_validation_batches(args.replays, args.batch_size)
    train_loader = iter(
        make_loader(args.replays, "train", args.batch_size, args.workers, seed=start_step, pin_memory=device == "cuda")
    )

    started = time.time()
    last_saved = start_step
    for step in range(start_step + 1, args.steps + 1):
        lr = lr_for_step(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch = to_device(next(train_loader), device)
        with autocast(device, precision):
            loss, parts = pretrainer(batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pretrainer.parameters(), 1.0)
        optimizer.step()

        if step % PRINT_EVERY == 0:
            rate = PRINT_EVERY * args.batch_size / max(time.time() - started, 1e-6)
            print(f"step {step:5d}  lr {lr:.1e}  loss {loss.item():.3f}  ({fmt_parts(parts)})  {rate:.0f} samp/s", flush=True)
            started = time.time()
        if step % EVAL_EVERY == 0:
            val_loss, val_parts = evaluate(pretrainer, val_batches, device, precision)
            print(f"step {step:5d}  VAL         {val_loss:.3f}  ({fmt_parts(val_parts)})", flush=True)
        if step % SAVE_EVERY == 0:
            save_checkpoint(args.out, pretrainer, optimizer, step)
            last_saved = step

    if last_saved != args.steps:
        save_checkpoint(args.out, pretrainer, optimizer, args.steps)


if __name__ == "__main__":
    main()
