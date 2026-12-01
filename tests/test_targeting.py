"""Tests for the Cerebellum targeting reflex (`targeting.py`) verified inside `sim.py`."""

import pytest

from conftest import sample_games
from functions.replay import Replay
from functions.sim import HIT_PLANET, P_ID, P_OWNER, P_SHIPS, make_state_from_obs, simulate_turn
from functions.targeting import TargetSolver, aim


def _simulate_shot(obs, src_id, angle, ships, max_turns):
    """Launch one fleet in `sim.py` and return (hit_kind, hit_planet_id, eta) or None."""
    state = make_state_from_obs(obs)
    player = int(obs["player"])
    n_players = max(player + 1, int(state["planets"][:, P_OWNER].max()) + 1, 2)
    moves = [[] for _ in range(n_players)]
    moves[player] = [[int(src_id), float(angle), int(ships)]]

    state, events = simulate_turn(state, moves)
    launched_id = state["launched"][0]
    assert launched_id >= 0, "order was rejected by simulator"

    for fid, _, _, kind, pid in events:
        if fid == launched_id:
            on_board = pid in set(state["planets"][:, P_ID].astype(int).tolist())
            return (kind if on_board else "expired_comet"), pid, 1

    for turn in range(2, max_turns + 1):
        state, events = simulate_turn(state)
        for fid, _, _, kind, pid in events:
            if fid == launched_id:
                on_board = pid in set(state["planets"][:, P_ID].astype(int).tolist())
                return (kind if on_board else "expired_comet"), pid, turn
    return None


def _base_obs(planets, step=5, w=0.04, comets=None):
    comets = comets or []
    return {
        "player": 0,
        "step": step,
        "angular_velocity": w,
        "planets": planets,
        "fleets": [],
        "comets": comets,
        "comet_planet_ids": [pid for g in comets for pid in g["planet_ids"]],
    }


def test_hits_static_and_orbiting_and_turn_zero():
    """Exact hit on static target, orbiting target, and during the turn-0 rotation pause."""
    planets = [
        [0, 0, 88.0, 88.0, 2.0, 50, 3],   # static source in Q1
        [1, -1, 15.0, 88.0, 2.0, 10, 2],  # static target in Q2 (clear of sun)
        [2, -1, 68.0, 30.0, 1.5, 10, 2],  # orbiting target approaching Q1 (speed ~1.35 > 1-ship speed 1.0)
    ]
    for step in (0, 10):
        obs = _base_obs(planets, step=step, w=0.05)
        for tgt_id, ships in ((1, 20), (2, 1), (2, 40)):
            hit = aim(obs, 0, tgt_id, ships)
            assert hit is not None, f"failed to solve step={step} tgt={tgt_id} ships={ships}"
            angle, eta = hit
            outcome = _simulate_shot(obs, 0, angle, ships, eta + 2)
            assert outcome == (HIT_PLANET, tgt_id, eta)


def test_blocks_sun_and_intervening_planet():
    """Shots directly through the sun or behind another planet must return None."""
    # Opposite corners across the sun (50, 50)
    obs_sun = _base_obs([
        [0, 0, 15.0, 15.0, 1.5, 50, 2],
        [1, -1, 85.0, 85.0, 1.5, 10, 2],
    ])
    assert aim(obs_sun, 0, 1, 50) is None

    # Big static blocker right in front of the target
    obs_blocked = _base_obs([
        [0, 0, 10.0, 85.0, 1.5, 50, 2],
        [1, -1, 30.0, 85.0, 3.0, 10, 2],
        [2, -1, 50.0, 85.0, 1.0, 10, 2],
    ])
    assert aim(obs_blocked, 0, 2, 50) is None


def test_hits_moving_comet_and_rejects_expiring_comet():
    """Intercepts a fast-moving comet before it exits, and returns None if it expires first."""
    comet_path = [[10.0 + 4.0 * i, 85.0] for i in range(15)]
    obs_ok = _base_obs(
        [
            [0, 0, 40.0, 65.0, 1.5, 50, 2],
            [100, -1, comet_path[0][0], comet_path[0][1], 1.0, 5, 1],
        ],
        comets=[{"planet_ids": [100], "paths": [comet_path], "path_index": 0}],
    )
    hit = aim(obs_ok, 0, 100, 30)
    assert hit is not None
    angle, eta = hit
    assert _simulate_shot(obs_ok, 0, angle, 30, eta + 2) == (HIT_PLANET, 100, eta)

    # Comet on its final position (expires on tick 1 before combat) -> must not fire.
    obs_expired = _base_obs(
        [
            [0, 0, 40.0, 65.0, 1.5, 50, 2],
            [100, -1, comet_path[-1][0], comet_path[-1][1], 1.0, 5, 1],
        ],
        comets=[{"planet_ids": [100], "paths": [comet_path], "path_index": len(comet_path) - 1}],
    )
    assert aim(obs_expired, 0, 100, 30) is None


@pytest.mark.replays
def test_exact_hits_on_real_replay_states():
    """Every shot returned by `TargetSolver` on real game maps must land on the exact target & tick."""
    paths = sample_games(per_group=1)[:4]
    tested = 0
    for path in paths:
        game = Replay(path)
        for t in (0, min(55, len(game) - 1)):
            obs = game.observation(t, player=0)
            obs["fleets"] = []  # isolate our single test fleet
            solver = TargetSolver(obs, max_turns=60)
            mine = [p for p in obs["planets"] if p[P_OWNER] == 0 and p[P_SHIPS] > 0]
            others = [p for p in obs["planets"] if p[P_OWNER] != 0][:6]
            for src in mine[:2]:
                for tgt in others:
                    ships = max(1, min(int(src[P_SHIPS]), 15))
                    hit = solver.solve(src[P_ID], tgt[P_ID], ships)
                    if hit is None:
                        continue
                    angle, eta = hit
                    outcome = _simulate_shot(obs, src[P_ID], angle, ships, eta + 1)
                    assert outcome == (HIT_PLANET, int(tgt[P_ID]), eta), (
                        f"{path.name} t={t} {src[P_ID]}->{tgt[P_ID]}: expected eta={eta}, got {outcome}"
                    )
                    tested += 1
    assert tested >= 10
