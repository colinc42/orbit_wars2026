"""Tests for the Sensory Cortex (`StateEncoder`) and `EncoderPretrainer`."""

import pytest
import torch

from conftest import REPLAY_ROOT
from functions.dataset import ForecastDataset, collate, split_games
from planner_approach.encoder import EncoderPretrainer, StateEncoder

BATCH = 32


@pytest.mark.replays
def test_one_pretraining_step():
    if not split_games(REPLAY_ROOT, "train"):
        pytest.skip("no forecast files yet: run python precompute.py --games 20")

    stream = iter(ForecastDataset(REPLAY_ROOT, "train", pool_size=8, samples_per_game=8))
    batch = collate([next(stream) for _ in range(BATCH)])
    assert batch["planets"].shape == (BATCH, 44, 146)
    assert batch["pmask"].shape == (BATCH, 44)
    assert batch["global"].shape == (BATCH, 20)
    assert set(batch) == {
        "planets", "pmask", "global", "win", "future_share", "owned_mask", "launched", "launch_frac"
    }

    encoder = StateEncoder()
    pretrainer = EncoderPretrainer(encoder)
    optimizer = torch.optim.AdamW(pretrainer.parameters(), lr=1e-3)

    z_local, z_global = encoder(batch)
    assert z_local.shape == (BATCH, 44, 128)
    assert z_global.shape == (BATCH, 128)
    assert (z_local[~batch["pmask"]] == 0).all()

    loss, parts = pretrainer(batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert set(parts) == {"owner", "ships", "fc", "fid", "glob", "map", "reg", "win", "share", "bc_gate", "bc_frac"}


def test_padding_does_not_change_outputs():
    """Garbage values in padded slots must not change `z_local` or `z_global`."""
    torch.manual_seed(0)
    encoder = StateEncoder().eval()
    batch = {
        "planets": torch.randn(2, 44, 146),
        "pmask": torch.zeros(2, 44, dtype=torch.bool),
        "global": torch.randn(2, 20),
    }
    batch["pmask"][:, :30] = True

    z_local_1, z_global_1 = encoder(batch)
    batch["planets"][:, 30:] = torch.randn(2, 14, 146) * 100.0
    z_local_2, z_global_2 = encoder(batch)

    assert torch.allclose(z_local_1, z_local_2, atol=1e-5)
    assert torch.allclose(z_global_1, z_global_2, atol=1e-5)
    assert (z_local_2[:, 30:] == 0).all()


def test_permutation_equivariance():
    """Shuffling planet slots must permute `z_local` identically and leave `z_global` unchanged."""
    torch.manual_seed(1)
    encoder = StateEncoder().eval()
    pmask = torch.zeros(1, 44, dtype=torch.bool)
    pmask[:, :25] = True
    planets = torch.randn(1, 44, 146) * pmask.unsqueeze(-1)
    glob = torch.randn(1, 20)

    z_local_1, z_global_1 = encoder({"planets": planets, "pmask": pmask, "global": glob})

    perm = torch.randperm(44)
    z_local_2, z_global_2 = encoder({"planets": planets[:, perm], "pmask": pmask[:, perm], "global": glob})

    assert torch.allclose(z_local_2, z_local_1[:, perm], atol=1e-5)
    assert torch.allclose(z_global_2, z_global_1, atol=1e-5)
