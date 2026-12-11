"""Kaggle Rank #2 Gold Medal Competitor: Hober Malloc by SimJeg (Final LB Score: 1800.1).

Source: https://github.com/SimJeg/orbit-wars
Architecture: Single 4.3M-parameter ModernBERT + 1D-CNN policy (shared 2P & 4P) trained
via 10B steps of self-play in JAX. Uses a 20-step exact forward planet ledger +
short-horizon (ETA < 20) all-in orbital intercepts via `functions/sim.py` and
`functions/targeting.py` (pure Python + JAX bridge — no Rust compilation required).
"""

import os
import sys
from pathlib import Path

from functions.sim import (
    HIT_PLANET,
    P_ID,
    P_OWNER,
    P_PROD,
    P_SHIPS,
    make_state_from_obs,
    simulate_turn,
)
from functions.targeting import TargetSolver

_PACK_DIR = Path(__file__).resolve().parent / "_packs" / "hober_malloc"
_SHARED_POLICY = None
_LAUNCH_THRESHOLD = 0.53
_MAX_TIMESTEPS = 20


def _obs_get(obs, key, default=None):
    return obs.get(key, default) if isinstance(obs, dict) else getattr(obs, key, default)


def _normalize_obs_dict(obs):
    """Ensure `ow_runtime.features` receives a plain Python dict with standard Kaggle keys."""
    comets = []
    for grp in _obs_get(obs, "comets", []) or []:
        comets.append(
            {
                "planet_ids": list(_obs_get(grp, "planet_ids", []) or []),
                "paths": [list(pt) for pt in (_obs_get(grp, "paths", []) or [])],
                "path_index": int(_obs_get(grp, "path_index", 0) or 0),
            }
        )
    planets = [list(p) for p in (_obs_get(obs, "planets", []) or [])]
    init_planets = [list(p) for p in (_obs_get(obs, "initial_planets", planets) or planets)]
    fleets = [list(f) for f in (_obs_get(obs, "fleets", []) or [])]
    return {
        "step": int(_obs_get(obs, "step", 0) or 0),
        "player": int(_obs_get(obs, "player", 0) or 0),
        "angular_velocity": float(_obs_get(obs, "angular_velocity", 0.0) or 0.0),
        "planets": planets,
        "initial_planets": init_planets,
        "fleets": fleets,
        "comets": comets,
        "comet_planet_ids": list(_obs_get(obs, "comet_planet_ids", []) or []),
    }


def _get_policy():
    global _SHARED_POLICY
    if _SHARED_POLICY is not None:
        return _SHARED_POLICY

    if str(_PACK_DIR) not in sys.path:
        sys.path.insert(0, str(_PACK_DIR))

    os.environ["OW_MODEL_PATH"] = str(_PACK_DIR / "checkpoint" / "weight.npz")
    os.environ.setdefault("OW_MAX_TIMESTEPS", str(_MAX_TIMESTEPS))
    os.environ.setdefault("OW_ROTATION_TTA", "1")
    # In 2P games, SimJeg's opponent_tta duplicates the 4 rotations twice (2x compute for identical logits)
    os.environ.setdefault("OW_OPPONENT_TTA", "0")

    from ow_runtime.policy_server import Policy

    _SHARED_POLICY = Policy()
    return _SHARED_POLICY


def _build_forward_ledger(st0, player, max_timesteps=_MAX_TIMESTEPS):
    """Exact 20-step no-launch rollout producing SimJeg's `(owners, ships, valid, ships_for_capture)`."""
    owners = {}
    ships = {}
    valid = {}
    needs = {}
    prev = {}

    # eta = 0 (current board)
    for row in st0["planets"]:
        pid = int(row[P_ID])
        ow = int(row[P_OWNER])
        sh = int(row[P_SHIPS])
        pr = int(row[P_PROD])
        owners[pid] = [-1] * max_timesteps
        ships[pid] = [0] * max_timesteps
        valid[pid] = [False] * max_timesteps
        needs[pid] = [0] * max_timesteps

        owners[pid][0] = ow
        ships[pid][0] = sh
        valid[pid][0] = True
        needs[pid][0] = 0 if ow == player else max(0, sh) + 1
        prev[pid] = (ow, sh, pr)

    # eta = 1 .. max_timesteps - 1
    st = st0
    for eta in range(1, max_timesteps):
        st, events = simulate_turn(st, moves=None)
        arrivals_by_pid = {}
        for _, f_owner, f_ships, kind, hit_pid in events:
            if kind == HIT_PLANET and hit_pid >= 0:
                arrivals_by_pid.setdefault(hit_pid, []).append((int(f_owner), int(f_ships)))

        for row in st["planets"]:
            pid = int(row[P_ID])
            if pid not in owners:
                continue
            ow = int(row[P_OWNER])
            sh = int(row[P_SHIPS])
            pr = int(row[P_PROD])
            owners[pid][eta] = ow
            ships[pid][eta] = sh
            valid[pid][eta] = True

            if ow == player:
                needs[pid][eta] = 0
            else:
                p_ow, p_sh, p_pr = prev.get(pid, (ow, sh, pr))
                pre_arr = p_sh + (p_pr if p_ow != -1 else 0)
                player_arr = 0
                other_arr = {}
                for a_ow, a_sh in arrivals_by_pid.get(pid, ()):
                    if a_ow == player:
                        player_arr += a_sh
                    else:
                        other_arr[a_ow] = other_arr.get(a_ow, 0) + a_sh
                strongest_other = max(other_arr.values(), default=0)
                if p_ow == player:
                    needed = strongest_other - max(0, pre_arr) - player_arr
                else:
                    needed = strongest_other + max(0, pre_arr) + 1 - player_arr
                needs[pid][eta] = max(0, int(needed))
            prev[pid] = (ow, sh, pr)

    return [[pid, owners[pid], ships[pid], valid[pid], needs[pid]] for pid in owners]


def _expiring_owned_comets(obs_d, owned_ids):
    expiring = set()
    for grp in obs_d["comets"]:
        idx = int(grp["path_index"])
        for pid, path in zip(grp["planet_ids"], grp["paths"]):
            if int(pid) in owned_ids and (len(path) - idx) <= 2:
                expiring.add(int(pid))
    return expiring


def make_agent():
    """Return an episode-isolated callable sharing the cached JAX ModernBERT policy."""
    policy = _get_policy()
    req_counter = [1]

    def _run(obs, config=None):
        obs_d = _normalize_obs_dict(obs)
        player = obs_d["player"]
        planets = obs_d["planets"]
        if not planets:
            return []

        owned = {int(p[P_ID]): int(p[P_SHIPS]) for p in planets if int(p[P_OWNER]) == player and int(p[P_SHIPS]) > 0}
        if not owned:
            return []

        st0 = make_state_from_obs(obs_d)
        solver = TargetSolver(st0, max_turns=_MAX_TIMESTEPS - 1)
        all_pids = [int(p[P_ID]) for p in planets]

        # Build exact short-horizon (ETA < 20) all-in candidate routes
        route_angles = {}
        candidate_pairs = []
        for src_id, src_ships in owned.items():
            for tgt_id in all_pids:
                if tgt_id == src_id:
                    continue
                hit = solver.solve(src_id, tgt_id, src_ships)
                if hit is not None and hit[1] < _MAX_TIMESTEPS:
                    route_angles[(src_id, tgt_id)] = hit[0]
                    candidate_pairs.append([src_id, tgt_id])

        if not candidate_pairs:
            return []

        req = {
            "id": req_counter[0],
            "player": player,
            "observation": obs_d,
            "states": _build_forward_ledger(st0, player, max_timesteps=_MAX_TIMESTEPS),
            "candidates": candidate_pairs,
        }
        req_counter[0] += 1

        resp = policy.predict(req)
        if resp.get("status") != "OK":
            return []

        expiring = _expiring_owned_comets(obs_d, owned)
        moves = []
        for src_id, launch_prob, target_id, _ in resp.get("decisions", []):
            src_id = int(src_id)
            if target_id is None:
                continue
            target_id = int(target_id)
            if float(launch_prob) < _LAUNCH_THRESHOLD and src_id not in expiring:
                continue
            angle = route_angles.get((src_id, target_id))
            ships = owned.get(src_id, 0)
            if angle is not None and ships > 0:
                moves.append([src_id, float(angle), int(ships)])
        return moves

    return _run


_DEFAULT = None


def agent(obs, config=None):
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = make_agent()
    return _DEFAULT(obs, config)
