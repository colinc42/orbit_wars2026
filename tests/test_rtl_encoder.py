"""Tests for the decoupled Spatial-Graph `SensoryEncoder`, `MemoryCompressor`, and `DreamDecoder`."""

import pytest
import torch

from conftest import REPLAY_ROOT
from functions.dataset import ForecastDataset, collate, split_games
from functions.features import GLOBAL_FEATS, N_SLOTS, PLANET_FEATS
from rtl_encoder import (
    D_DREAM,
    D_GLOBAL,
    D_LOCAL,
    ConceptAxes,
    DreamDecoder,
    MemoryCompressor,
    SensoryEncoder,
    SensoryPretrainer,
    dream_grounding_loss,
    load_sensory_encoder,
    slot_diversity_loss,
)


def _fake_batch(B=6, n_real=20):
    pmask = torch.zeros(B, N_SLOTS, dtype=torch.bool)
    pmask[:, :n_real] = True
    planets = torch.rand(B, N_SLOTS, PLANET_FEATS) * 0.2
    planets[:, :, :2] = torch.rand(B, N_SLOTS, 2) * 1.8 - 0.9
    planets[:, :, 7] = 0.5
    planets[:, :, 11:16] = 0.0
    owners = torch.randint(0, 5, (B, N_SLOTS, 1))
    planets[:, :, 11:16].scatter_(-1, owners, 1.0)
    planets = planets * pmask.unsqueeze(-1)

    owned = torch.zeros(B, N_SLOTS, dtype=torch.bool)
    owned[:, :5] = True
    launched = torch.zeros(B, N_SLOTS)
    launched[:, 0] = 1.0
    launch_frac = torch.zeros(B, N_SLOTS)
    launch_frac[:, 0] = 0.5

    return {
        "planets": planets,
        "pmask": pmask,
        "global": torch.randn(B, GLOBAL_FEATS) * 0.2,
        "win": torch.randint(0, 2, (B,), dtype=torch.float32),
        "future_share": torch.rand(B),
        "owned_mask": owned,
        "launched": launched,
        "launch_frac": launch_frac,
    }


def test_sensory_encoder_shapes_padding_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    batch = _fake_batch(B=4, n_real=18)
    enc = SensoryEncoder(d_local=D_LOCAL, d_global=D_GLOBAL).eval()

    z_local, z_global = enc(batch)
    assert z_local.shape == (4, N_SLOTS, D_LOCAL)
    assert z_global.shape == (4, D_GLOBAL)
    assert (z_local[:, 18:] == 0).all()

    # Garbage in padded slots must have ZERO effect on real outputs.
    noisy = {k: v.clone() for k, v in batch.items()}
    noisy["planets"][:, 18:] = 999.0
    z_local_2, z_global_2 = enc(noisy)
    assert torch.allclose(z_local, z_local_2, atol=1e-5)
    assert torch.allclose(z_global, z_global_2, atol=1e-5)

    # Save & reload checkpoint round-trip.
    ckpt_path = tmp_path / "rtl_sensory.pt"
    torch.save({"config": enc.config, "encoder": enc.state_dict()}, ckpt_path)
    loaded = load_sensory_encoder(ckpt_path)
    z_l3, z_g3 = loaded(batch)
    assert torch.allclose(z_local, z_l3, atol=1e-6)
    assert torch.allclose(z_global, z_g3, atol=1e-6)


@pytest.mark.parametrize("n_queries", [4, 6, 8])
def test_memory_compressor_adjustable_queries_and_dream_decoder(n_queries):
    torch.manual_seed(1)
    batch = _fake_batch(B=8, n_real=22)
    enc = SensoryEncoder(d_local=D_LOCAL, d_global=D_GLOBAL).eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    comp = MemoryCompressor(d_local=D_LOCAL, d_global=D_GLOBAL, n_queries=n_queries, d_slot=32, d_dream=D_DREAM)
    dec = DreamDecoder(d_dream=D_DREAM, d_global=D_GLOBAL, n_queries=n_queries)
    axes = ConceptAxes(d_dream=D_DREAM, d_global=D_GLOBAL)

    with torch.no_grad():
        z_local, z_global = enc(batch)

    z_dream, attn = comp(z_local, z_global, batch["pmask"])
    assert z_dream.shape == (8, D_DREAM)
    assert attn.shape == (8, n_queries, N_SLOTS)
    # First d_global dims are the exact drift-free frozen z_global anchor.
    assert torch.allclose(z_dream[:, :D_GLOBAL], z_global)
    # Zero attention weight placed on padded slots; rows sum to 1.
    assert (attn[:, :, 22:] == 0).all()
    assert torch.allclose(attn.sum(dim=-1), torch.ones(8, n_queries), atol=1e-5)

    loss, parts = dream_grounding_loss(dec, z_dream, attn, batch, concept_axes=axes)
    assert torch.isfinite(loss)
    assert set(parts) == {"d_glob", "d_map", "d_slot", "d_div", "d_vic", "d_con"}
    assert axes.unit_directions().shape == (4, D_DREAM)
    assert slot_diversity_loss(attn).item() >= 0.0

    loss.backward()
    assert comp.base_queries.grad is not None and torch.isfinite(comp.base_queries.grad).all()
    assert all(p.grad is None for p in enc.parameters())


@pytest.mark.replays
def test_real_replay_pretraining_step():
    if not split_games(REPLAY_ROOT, "train"):
        pytest.skip("no forecast files yet")

    stream = iter(ForecastDataset(REPLAY_ROOT, "train", pool_size=8, samples_per_game=8))
    batch = collate([next(stream) for _ in range(16)])

    enc = SensoryEncoder()
    pretrainer = SensoryPretrainer(enc)
    opt = torch.optim.AdamW(pretrainer.parameters(), lr=1e-3)

    loss, parts = pretrainer(batch)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in enc.parameters())
