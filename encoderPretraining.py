"""Pretrain a StateEncoder as an autoencoder, then save it.

The idea: the encoder squeezes a game state into one vector z, and a decoder gets only
z and tries to rebuild the encoder's original input (planets, planet mask, global
features). Both are trained together to make the rebuild as good as possible. That
forces z to keep the important information about the state. Afterwards the decoder
can be thrown away and the encoder reused, for example as the start of a policy or
value network.

Run it from the project folder:

    .venv\\Scripts\\python encoderPretraining.py

It needs the forecast files in replay_memory/forecast/. If that folder does not exist
yet, make it first (this takes a while; --games 20 is enough to try things out):

    .venv\\Scripts\\python -m AI_stuff.precompute --workers 8

The model is saved to checkpoints/pretrained_encoder.pt every SAVE_EVERY steps and at
the end.

----------------------------------------------------------------------------------------
Loading the trained encoder later
----------------------------------------------------------------------------------------
The saved file holds the encoder's settings (d, n_layers, n_heads) and its weights, so
you can rebuild it exactly:

    import torch
    from Encoder import StateEncoder

    checkpoint = torch.load("checkpoints/pretrained_encoder.pt")
    encoder = StateEncoder(**checkpoint["config"])         # same size as when it was saved
    encoder.load_state_dict(checkpoint["encoder"])         # the trained weights
    encoder.eval()                                         # for inference; call .train() to keep training it

    z = encoder(batch)                                     # [B, d]

The decoder is saved too (checkpoint["decoder"]), in case you want to continue the
pretraining later. Load it the same way with StateDecoder(**checkpoint["config"]).
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from AI_stuff.dataset import ForecastDataset, collate
from Decoder import StateDecoder, reconstruction_loss
from Encoder import StateEncoder
from trainingUtils import to_device

# ---- Where things are ----
ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "replay_memory"
SAVE_PATH = ROOT / "checkpoints" / "pretrained_encoder.pt"

# ---- Model size (the decoder uses the same settings as the encoder) ----
CONFIG = {"d": 128, "n_layers": 3, "n_heads": 4}

# ---- Training settings ----
STEPS = 5000              # number of training batches
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
WORKERS = 4               # processes building samples in the background (the slow part)
PRINT_EVERY = 50          # steps between training-loss printouts
EVAL_EVERY = 250          # steps between validation checks
VALIDATION_BATCHES = 10   # size of the fixed validation set, in batches
SAVE_EVERY = 1000         # steps between saves, so a long run is not lost if it stops


def make_loader(split, seed):
    """A DataLoader that gives batches of samples from the 'train' or 'validation' games.

    The dataset is an endless stream, so the loader never runs out.
    """
    dataset = ForecastDataset(REPLAYS, split, seed=seed)
    return DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate, num_workers=WORKERS)


def fixed_validation_batches():
    """Draw a few validation batches once, so every check is scored on the same samples."""
    loader = iter(make_loader("validation", seed=1))
    return [next(loader) for _ in range(VALIDATION_BATCHES)]


@torch.no_grad()      # no gradients needed: we only measure, we don't learn here
def validation_loss(encoder, decoder, batches, device):
    """Average reconstruction loss over the validation batches."""
    encoder.eval()
    decoder.eval()
    total = 0.0
    for batch in batches:
        batch = to_device(batch, device)
        loss, _ = reconstruction_loss(decoder(encoder(batch)), batch)
        total += loss.item()
    encoder.train()
    decoder.train()
    return total / len(batches)


def save(encoder, decoder, step):
    """Save both models' weights and the settings needed to rebuild them."""
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": CONFIG,
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "step": step,
    }, SAVE_PATH)
    print(f"saved to {SAVE_PATH}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on {device}")

    encoder = StateEncoder(**CONFIG).to(device)
    decoder = StateDecoder(**CONFIG).to(device)

    # One optimizer updates both networks, since they learn together.
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)

    print("drawing the validation set...")
    validation = fixed_validation_batches()
    train_batches = iter(make_loader("train", seed=0))

    for step in range(1, STEPS + 1):
        batch = to_device(next(train_batches), device)

        # Encode the state, decode it again, and see how close we got.
        z = encoder(batch)                                     # [B, d]
        prediction = decoder(z)                                # planets, pmask_logit, global
        loss, parts = reconstruction_loss(prediction, batch)

        # Standard training step: clear old gradients, compute new ones, update the weights.
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)        # stops one bad batch from making a huge update
        optimizer.step()

        if step % PRINT_EVERY == 0:
            details = "  ".join(f"{name} {value:.4f}" for name, value in parts.items())
            print(f"step {step:5d}  loss {loss.item():.4f}  ({details})")
        if step % EVAL_EVERY == 0:
            print(f"step {step:5d}  validation loss {validation_loss(encoder, decoder, validation, device):.4f}")
        if step % SAVE_EVERY == 0:
            save(encoder, decoder, step)

    save(encoder, decoder, STEPS)


# The DataLoader workers on Windows re-import this file; this check keeps them from
# starting their own training run.
if __name__ == "__main__":
    main()
