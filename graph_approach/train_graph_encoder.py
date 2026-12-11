"""Pretrain the LGN-V1 Spatial-Graph Encoder (`LGNV1GraphEncoder`) on replay_memory/.

    .venv\\Scripts\\python graph_approach/train_graph_encoder.py
    .venv\\Scripts\\python graph_approach/train_graph_encoder.py --steps 12000 --window 4 --batch-size 64 --workers 6
    .venv\\Scripts\\python graph_approach/train_graph_encoder.py --resume graph_approach/checkpoints/graph_encoder.pt

Reuses precision, LR schedule, and formatting helpers from root `train_encoder.py`.
Saves checkpoints to `graph_approach/checkpoints/graph_encoder.pt` (load with
`graph_approach.graph_encoder.load_graph_encoder`).
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_GRAPH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _GRAPH_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from graph_approach.graph_encoder import (
    D_MODEL,
    LOCAL_FLIGHT_TURNS,
    MLP_RATIO,
    N_HEADS,
    N_M_LAYERS,
    N_P_LAYERS,
    TRN_SIGMA_TURNS,
    LGNV1GraphEncoder,
    LGNV1Pretrainer,
)
from graph_approach.seq_dataset import TrajectoryDataset, collate_windows
from functions.nn_utils import autocast, default_precision, fmt_parts, lr_for_step, to_device

REPLAYS = _REPO_ROOT / "replay_memory"
DEFAULT_OUT = _GRAPH_DIR / "checkpoints" / "graph_encoder.pt"

STEPS = 12000
WINDOW = 4
BATCH_SIZE = 64          # 64 windows x 4 turns = 256 frames per optimizer step
LEARNING_RATE = 5e-4
WORKERS = 4
PRINT_EVERY = 100
EVAL_EVERY = 500
SAVE_EVERY = 2000
VAL_BATCHES = 10


def make_loader(replays, split, window, batch_size, workers, seed, pin_memory):
    ds = TrajectoryDataset(replays, split, window=window, seed=seed)
    return DataLoader(ds, batch_size=batch_size, collate_fn=collate_windows, num_workers=workers, pin_memory=pin_memory)


def fixed_validation_batches(replays, window, batch_size):
    loader = iter(make_loader(replays, "validation", window, batch_size, workers=0, seed=1, pin_memory=False))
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
            loss, parts = pretrainer(batch, token_masks=mask)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replays", default=str(REPLAYS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--resume", help="checkpoint to resume from")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--window", type=int, default=WINDOW, help="consecutive turns per streaming window")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--d", type=int, default=D_MODEL)
    ap.add_argument("--m-layers", type=int, default=N_M_LAYERS)
    ap.add_argument("--p-layers", type=int, default=N_P_LAYERS)
    ap.add_argument("--heads", type=int, default=N_HEADS)
    ap.add_argument("--local-turns", type=float, default=LOCAL_FLIGHT_TURNS)
    ap.add_argument("--trn-sigma", type=float, default=TRN_SIGMA_TURNS)
    ap.add_argument("--mask-ratio", type=float, default=0.20)
    ap.add_argument("--mod-l1", type=float, default=0.05, help="L1 sparsity penalty on thalamic modulation")
    ap.add_argument("--layer6-weight", type=float, default=2.0, help="weight on Layer-6 next-turn prediction MSE")
    ap.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = default_precision(device) if args.precision == "auto" else args.precision
    if precision == "bf16" and device == "cuda":
        torch.set_float32_matmul_precision("high")

    config = {
        "d": args.d,
        "n_m_layers": args.m_layers,
        "n_p_layers": args.p_layers,
        "n_heads": args.heads,
        "mlp_ratio": MLP_RATIO,
        "local_turns": args.local_turns,
        "trn_sigma": args.trn_sigma,
    }
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        config = ckpt["config"]

    encoder = LGNV1GraphEncoder(**config)
    pretrainer = LGNV1Pretrainer(
        encoder,
        mask_ratio=args.mask_ratio,
        mod_l1_weight=args.mod_l1,
        layer6_weight=args.layer6_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(pretrainer.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.resume:
        pretrainer.load_state_dict(ckpt["pretrainer"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]

    n_params = sum(p.numel() for p in encoder.parameters())
    print(
        f"LGNV1GraphEncoder ({n_params:,} params, M={encoder.d_m}/P={encoder.d_p}/K={encoder.d_k}, "
        f"window={args.window}) on {device} ({precision})",
        flush=True,
    )

    print(f"Drawing {VAL_BATCHES} validation batches...", flush=True)
    val_batches = fixed_validation_batches(args.replays, args.window, args.batch_size)
    train_loader = iter(
        make_loader(
            args.replays,
            "train",
            args.window,
            args.batch_size,
            args.workers,
            seed=start_step,
            pin_memory=device == "cuda",
        )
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
            frames = PRINT_EVERY * args.batch_size * args.window
            rate = frames / max(time.time() - started, 1e-6)
            print(f"step {step:5d}  lr {lr:.1e}  loss {loss.item():.3f}  ({fmt_parts(parts)})  {rate:.0f} fr/s", flush=True)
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
