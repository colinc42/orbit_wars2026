"""Tests for competitor loading, Elo estimation, replay appending, and Kaggle JSON conversion."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from functions.competitors import (
    estimate_agent_elo,
    estimate_kaggle_standing,
    fit_calibrated_elos,
    fit_pool_elos,
    list_competitors,
)
from functions.eval_bots import ALL_MODES, _calibration_pairs, competitor_pool, top_competitor_pool
from functions.fastsim import FastGame, as_callable
from functions.generate_custom_replays import NEURAL_SPECS, plan_matchups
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


def test_multi_anchor_calibration_and_kaggle_standing():
    """Multi-anchor affine calibration recovers Kaggle scale/offset and maps to official LB rank."""
    # True Kaggle ratings stretched by 1.3x relative to standard Bradley-Terry Elo
    true_kaggle = {"bot_a": 850.0, "bot_b": 1150.0, "bot_c": 1400.0, "bot_d": 1700.0}
    true_scale = 225.0
    names = list(true_kaggle)
    records = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            p = 1.0 / (1.0 + np.exp(-(true_kaggle[a] - true_kaggle[b]) / true_scale))
            n = 300
            wa = round(p * n)
            records.append((a, b, wa, n - wa, 0))

    anchors = {"bot_a": 850.0, "bot_b": 1150.0, "bot_d": 1700.0}
    fitted, meta = fit_calibrated_elos(records, anchors=anchors)
    assert meta["calibration"] == "multi_anchor_affine"
    assert meta["r2"] > 0.99
    assert abs(fitted["bot_c"] - 1400.0) < 25.0

    # Estimate a 1500-score agent using the calibrated scale
    results = []
    for name, r_opp in fitted.items():
        p = 1.0 / (1.0 + np.exp(-(1500.0 - r_opp) / meta["elo_scale"]))
        w = round(p * 60)
        results.append((name, w, 60 - w, 0))
    est, se = estimate_agent_elo(results, fitted, elo_scale=meta["elo_scale"])
    assert abs(est - 1500.0) < 35.0
    assert se > 0.0

    # Official Kaggle leaderboard standing lookup (4,729 teams)
    gold = estimate_kaggle_standing(1700.0)
    silver = estimate_kaggle_standing(1200.0)
    bronze = estimate_kaggle_standing(1100.0)
    assert gold is not None and gold["medal"] == "Gold" and gold["rank"] <= 19
    assert silver is not None and silver["medal"] == "Silver" and silver["rank"] <= 236
    assert bronze is not None and bronze["medal"] == "Bronze" and bronze["rank"] <= 472


def test_graph_modes_and_calibration_schedule():
    for spec in ("graph_planner", "graph_1step", "graph_reactive", "planner", "1step", "reactive"):
        assert spec in NEURAL_SPECS
        assert spec in ALL_MODES

    pool = competitor_pool()
    pairs = _calibration_pairs(pool, full_rr=False)
    # Every bot in the pool must appear in at least 4 calibration matchups
    counts = {b: 0 for b in pool}
    for a, b in pairs:
        counts[a] += 1
        counts[b] += 1
    assert all(c >= 4 for c in counts.values()), f"Under-connected bots: {counts}"
    top = top_competitor_pool()
    assert len(top) >= 6


def test_competitors_discovered_and_run_cleanly():
    comps = list_competitors()
    for expected in ("subham_v14", "kvatsa5", "ender", "luca", "mors_v45", "jacklvd_v2", "ow_proto", "exact_tactician"):
        assert expected in comps
    # Run 5 live turns with subham_v14 vs kvatsa5 and luca vs ow_proto
    for a_name, b_name in (("subham_v14", "kvatsa5"), ("luca", "ow_proto"), ("mors_v45", "jacklvd_v2")):
        game = FastGame(n_players=2, seed=12345)
        a, b = as_callable(a_name), as_callable(b_name)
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
