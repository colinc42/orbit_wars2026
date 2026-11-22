"""The coarse ship distribution target and the encoder-decoder."""

import numpy as np
import pytest
import torch

from conftest import REPLAY_ROOT, read_index
from dataset import GRID_N, ship_distribution
from features import start_turns
from grid_model import GRID_CELLS, GridModel, baseline_kl, grid_kl
from replay import Replay


@pytest.mark.replays
def test_distribution_sums_to_one_and_starts_look_the_same_to_everyone():
    for n_players in (2, 4):
        row = next(r for r in read_index() if len(r["agents"]) == n_players and r["start"] == "standard")
        game = Replay(REPLAY_ROOT / row["file"])
        turns = start_turns(game.planets(0), n_players)
        grids = [ship_distribution(game, 0, p, turns) for p in range(n_players)]
        for g in grids:
            assert g.shape == (4, GRID_N, GRID_N)
            assert abs(g.sum() - 1) < 1e-5
            half = GRID_N // 2
            assert g[0, half:, half:].sum() == g[0].sum() > 0   # my ships start in the top-right quarter
        for g in grids[1:]:
            assert np.allclose(g, grids[0])          # the opening is symmetric


def test_kl_is_zero_for_a_perfect_prediction():
    grid = torch.rand(3, 4, GRID_N, GRID_N)
    grid = grid / grid.sum((1, 2, 3), keepdim=True)
    assert grid_kl(torch.log(grid.flatten(1)), grid).abs() < 1e-5
    assert baseline_kl(grid, grid) < 1e-2
    model = GridModel()
    batch = {"planets": torch.randn(3, 44, 146), "pmask": torch.ones(3, 44, dtype=torch.bool),
             "global": torch.randn(3, 20)}
    assert model(batch).shape == (3, GRID_CELLS)
    assert grid_kl(model(batch), grid) > 0
