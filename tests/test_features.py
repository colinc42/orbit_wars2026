"""Test 4: canonical planet/global tokens from replays and live observations."""

import numpy as np
import pytest

from conftest import REPLAY_ROOT, read_index
from functions.features import (
    CURRENT_FEATS,
    GLOBAL_FEATS,
    INCOMING_FEATS,
    N_PLAYER_CLASSES,
    N_SLOTS,
    PLANET_FEATS,
    forecast_table,
    game_turns,
    global_token,
    obs_to_tokens,
    planet_tokens,
    start_turns,
)
from functions.forecast import N_BUCKETS, forecast_path, load_forecast
from functions.replay import Replay

ME, ENEMY_OPPOSITE = 0, 2


def games_with_forecast(n_players=None, start=None):
    rows = [r for r in read_index() if forecast_path(REPLAY_ROOT, r["file"]).exists()]
    if n_players:
        rows = [r for r in rows if len(r["agents"]) == n_players]
    if start:
        rows = [r for r in rows if r["start"] == start]
    if not rows:
        pytest.skip("no forecast files yet: run python precompute.py --games 20")
    return rows


def load(row):
    return Replay(REPLAY_ROOT / row["file"]), load_forecast(forecast_path(REPLAY_ROOT, row["file"]))


def incoming_block(planets):
    return planets[:, CURRENT_FEATS : CURRENT_FEATS + INCOMING_FEATS].reshape(-1, N_BUCKETS, N_PLAYER_CLASSES)


@pytest.mark.replays
def test_shapes_no_nan_and_zero_padding():
    for row in games_with_forecast()[:5]:
        game, fc = load(row)
        for t in range(0, len(game), 17):
            for player in range(game.n_players):
                planets, pmask, pids = planet_tokens(game, fc, t, player)
                g = global_token(game, fc, t, player)
                assert planets.shape == (N_SLOTS, PLANET_FEATS) == (44, 146)
                assert g.shape == (GLOBAL_FEATS,) == (20,)
                assert pmask.shape == pids.shape == (44,)
                assert np.isfinite(planets).all() and np.isfinite(g).all()
                n = len(game.planets(t))
                assert pmask.sum() == n and pmask[:n].all()
                assert (planets[~pmask] == 0).all() and (pids[~pmask] == -1).all()
                assert (np.diff(pids[:n]) > 0).all()


@pytest.mark.replays
def test_two_player_views_mirror_each_other():
    row = games_with_forecast(n_players=2, start="standard")[0]
    game, fc = load(row)
    turns = start_turns(game.planets(0), 2)
    assert (turns[1] - turns[0]) % 4 == 2

    for t in range(0, len(game), 7):
        p0, m0, ids0 = planet_tokens(game, fc, t, 0)
        p1, m1, ids1 = planet_tokens(game, fc, t, 1)
        assert np.array_equal(ids0, ids1)

        xy0 = np.round(p0[m0, :2], 3)
        xy1 = np.round(p1[m1, :2], 3)
        assert np.array_equal(xy0[np.lexsort(xy0.T)], xy1[np.lexsort(xy1.T)]), f"t={t}"

        in0, in1 = incoming_block(p0), incoming_block(p1)
        assert np.array_equal(in0[:, :, ME], in1[:, :, ENEMY_OPPOSITE]), f"t={t}"
        assert np.array_equal(in1[:, :, ME], in0[:, :, ENEMY_OPPOSITE]), f"t={t}"
        assert not in0[:, :, [1, 3]].any()


@pytest.mark.replays
def test_live_obs_matches_replay_tokens():
    """Live `obs_to_tokens` must match the precomputed replay tokens without train/inference skew."""
    row = games_with_forecast(n_players=4)[0]
    game, fc = load(row)
    turns = game_turns(game)
    for t in (0, 1, 25, min(75, len(game) - 1)):
        obs = game.observation(t, player=0)
        live = obs_to_tokens(obs, game.n_players, turns=turns)
        planets, pmask, pids = planet_tokens(game, fc, t, player=0)
        glob = global_token(game, fc, t, player=0)
        assert np.array_equal(live["pmask"], pmask)
        assert np.array_equal(live["pids"], pids)
        assert np.allclose(live["planets"], planets, atol=1e-4), f"planet mismatch at t={t}"
        assert np.allclose(live["global"], glob, atol=1e-4), f"global mismatch at t={t}"


@pytest.mark.replays
def test_print_one_forecast_table():
    row = games_with_forecast(n_players=4)[0]
    game, fc = load(row)
    best = max(
        (fc["fc_incoming"][game._p[t] + i].sum(), t, int(pid))
        for t in range(len(game))
        for i, pid in enumerate(game.planets(t)[:, 0])
    )
    _, t, pid = best
    print(f"\n{row['file']} ({row['agents']})")
    print(forecast_table(game, fc, t, 0, pid))
