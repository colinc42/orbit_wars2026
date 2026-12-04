"""Tests for competitor loading, Elo estimation, replay appending, and Kaggle JSON conversion."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from functions.competitors import estimate_agent_elo, fit_pool_elos, list_competitors
from functions.fastsim import FastGame, as_callable
from functions.generate_custom_replays import plan_matchups
from functions.import_kaggle_replays import convert_kaggle_episode
from functions.replay import Replay, append_replay, next_replay_index, play_and_record
from functions.sim import P_ID, P_OWNER, P_SHIPS, make_state, simulate_turn


def test_elo_fit_and_estimation_recovers_true_ratings():
    """Synthetic Bradley-Terry match results should recover true Elo ratings accurately."""
    true_elos = {"weak": 700.0, "mid": 1000.0, "subham_v14": 1224.0, "strong": 1450.0}
    names = list(true_elos)
    records = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            p = 1.0 / (1.0 + 10.0 ** ((true_elos[b] - true_elos[a]) / 400.0))
            n = 200
            wa = round(p * n)
            records.append((a, b, wa, n - wa, 0))

    fitted = fit_pool_elos(records, anchor_name="subham_v14", anchor_elo=1224.0)
    assert fitted["subham_v14"] == 1224.0
    for name, expected in true_elos.items():
        assert abs(fitted[name] - expected) < 15.0, f"{name}: got {fitted[name]}, expected {expected}"

    # Now estimate a 1,100-Elo agent against the fitted ladder
    results = []
    for name, r_opp in fitted.items():
        p = 1.0 / (1.0 + 10.0 ** ((r_opp - 1100.0) / 400.0))
        w = round(p * 40)
        results.append((name, w, 40 - w, 0))
    est, se = estimate_agent_elo(results, fitted)
    assert abs(est - 1100.0) < 20.0
    assert 15.0 < se < 60.0


def test_competitors_discovered_and_run_cleanly():
    comps = list_competitors()
    assert "subham_v14" in comps and "kvatsa5" in comps
    # Run 5 live turns with subham_v14 vs kvatsa5
    game = FastGame(n_players=2, seed=12345)
    a, b = as_callable("subham_v14"), as_callable("kvatsa5")
    for _ in range(5):
        if game.done:
            break
        game.step([a(game.observation(0), game.env.configuration), b(game.observation(1), game.env.configuration)])
    assert game.step_count == 5


def test_append_replay_and_custom_matchups():
    # Check custom matchup planner (self-play & pool)
    sp = plan_matchups(4, 2, ["planner", "planner"], [], seed=0)
    assert sp == [("planner", "planner")] * 4
    mp = plan_matchups(4, 2, ["planner"], ["subham_v14", "subham_v16"], seed=0)
    assert mp[0] == ("planner", "subham_v14") and mp[1] == ("subham_v16", "planner")

    # Record a real short game and append to a temporary replay_memory root
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert next_replay_index(root) == 0
        arrays, meta, rewards, steps = play_and_record(
            ["lead-sniper", "starter"],
            [as_callable("lead-sniper"), as_callable("starter")],
            seed=99,
            source="test_bench",
        )
        row = append_replay(root, arrays, precompute_now=True)
        assert row["index"] == 0 and row["source"] == "test_bench"
        assert next_replay_index(root) == 1
        assert (root / row["file"]).exists()
        assert (root / "forecast" / "000" / "g0000000.npz").exists()
        assert (root / "action_targets" / "000" / "g0000000.npz").exists()
        game = Replay(root / row["file"])
        assert len(game) == meta["n_states"]


def test_convert_kaggle_episode_matches_sim():
    """Build a synthetic Kaggle-format episode dict from FastGame and verify bit-exact conversion."""
    g = FastGame(n_players=2, seed=77)
    a, b = as_callable("lead-sniper"), as_callable("economist")
    steps = []

    def snap(actions):
        obs = g.shared
        return [
            {
                "action": actions[i],
                "observation": {
                    "player": i,
                    "step": g.step_count,
                    "angular_velocity": obs.angular_velocity,
                    "next_fleet_id": obs.next_fleet_id,
                    "planets": [list(p) for p in obs.planets],
                    "fleets": [list(f) for f in obs.fleets],
                    "comets": json.loads(json.dumps(obs.comets)),
                    "comet_planet_ids": list(obs.comet_planet_ids),
                },
            }
            for i in range(2)
        ]

    steps.append(snap([[], []]))
    for _ in range(15):
        if g.done:
            break
        acts = [a(g.observation(0), g.env.configuration), b(g.observation(1), g.env.configuration)]
        g.step(acts)
        steps.append(snap(acts))

    ep = {
        "id": 999999,
        "configuration": {"seed": 77, "episodeSteps": 500, "shipSpeed": 6.0, "cometSpeed": 4.0},
        "info": {"TeamNames": ["alpha", "beta"]},
        "rewards": [1, -1],
        "steps": steps,
    }
    arrays, meta = convert_kaggle_episode(ep)
    assert meta["n_states"] == len(steps) and meta["agents"] == ["kaggle-top10", "kaggle-top10"]

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "g.npz"
        np.savez_compressed(p, **arrays)
        rep = Replay(p)
        # Verify simulator reproduces every converted turn exactly
        for t in range(len(rep) - 1):
            moves = [rep.moves(t, pl) for pl in range(2)]
            nxt, _ = simulate_turn(make_state(rep, t), moves)
            want = rep.planets(t + 1)
            assert np.array_equal(nxt["planets"][:, P_ID], want[:, P_ID])
            assert np.array_equal(nxt["planets"][:, P_OWNER], want[:, P_OWNER])
            assert np.array_equal(nxt["planets"][:, P_SHIPS], want[:, P_SHIPS])
