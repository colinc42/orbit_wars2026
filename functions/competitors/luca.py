"""Kaggle Rank #13 Gold Medal Competitor: Luca (yijiey, Final LB Score: 1640.0).

Source: https://github.com/yijieyuan/kaggle-orbitwar
Architecture: Pure-NumPy self-play PPO OrbitNet19 + Econ-CNN + CoordFracGauss continuous
fraction head, with dedicated 2P (u55000) and 4P (u44000) checkpoints (~25 ms/turn on CPU).

Exposes `make_agent()` so weights load once per process while each game gets a fresh
`AgentState` instance (zero cross-game or cross-seat state leakage).
"""

import math
import sys
from pathlib import Path

import numpy as np

_LUCA_ROOT = Path(__file__).resolve().parent / "_packs" / "luca"
_DIR_2P = _LUCA_ROOT / "2p" / "inference"
_DIR_4P = _LUCA_ROOT / "4p" / "inference"

_CACHE_2P = None
_CACHE_4P = None
_MAX_COMET_PATH = 64

P_ID, P_OWNER, P_X, P_Y, P_R, P_SHIPS, P_PROD = range(7)
F_ID, F_OWNER, F_SHIPS = 0, 1, 6


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _load_2p():
    global _CACHE_2P
    if _CACHE_2P is None:
        if str(_DIR_2P) not in sys.path:
            sys.path.insert(0, str(_DIR_2P))
        import rl_infer as r2
        from engine import AgentState as AgentState2p

        w2 = r2.load_weights(str(_DIR_2P / "weights" / "weights_2p_u55000.npz"))
        _CACHE_2P = (r2, AgentState2p, w2)
    return _CACHE_2P


def _load_4p():
    global _CACHE_4P
    if _CACHE_4P is None:
        if str(_DIR_4P) not in sys.path:
            sys.path.insert(0, str(_DIR_4P))
        import rl_infer_4p as r4
        from engine_4p import AgentState as AgentState4p

        w4 = r4.load_weights(str(_DIR_4P / "weights" / "weights_4p_u44000.npz"))
        _CACHE_4P = (r4, AgentState4p, w4)
    return _CACHE_4P


def _obs_to_arr(obs, state, r_mod):
    planets = list(_get(obs, "planets", []) or [])
    fleets = list(_get(obs, "fleets", []) or [])
    av = float(_get(obs, "angular_velocity", 0.0) or 0.0)
    step = int(_get(obs, "step", 0) or 0)
    comet_pids = set(_get(obs, "comet_planet_ids", []) or [])
    initial = {ip[0]: ip for ip in (_get(obs, "initial_planets", planets) or planets)}
    cpath = {}
    for grp in (_get(obs, "comets", []) or []):
        ids = _get(grp, "planet_ids", []) or []
        paths = _get(grp, "paths", []) or []
        idx = _get(grp, "path_index", 0) or 0
        for pid, path in zip(ids, paths):
            cpath[pid] = (path, idx)

    P = len(planets)
    p_id = np.array([p[P_ID] for p in planets], np.int32)
    p_owner = np.array([p[P_OWNER] for p in planets], np.int32)
    p_x = np.array([p[P_X] for p in planets], np.float32)
    p_y = np.array([p[P_Y] for p in planets], np.float32)
    p_radius = np.array([p[P_R] for p in planets], np.float32)
    p_ships = np.array([p[P_SHIPS] for p in planets], np.int32)
    p_prod = np.array([p[P_PROD] for p in planets], np.int32)
    p_mask = np.ones(P, bool)
    p_is_comet = np.array([p[P_ID] in comet_pids for p in planets], bool)
    p_is_orbiting = np.zeros(P, bool)
    p_orbital_r = np.zeros(P, np.float32)
    p_orbital_a = np.zeros(P, np.float32)
    p_cpx = np.zeros((P, _MAX_COMET_PATH), np.float32)
    p_cpy = np.zeros((P, _MAX_COMET_PATH), np.float32)
    p_cidx = np.zeros(P, np.int32)
    p_clen = np.zeros(P, np.int32)

    for i, p in enumerate(planets):
        pid = p[P_ID]
        if not p_is_comet[i]:
            init = initial.get(pid)
            if init is not None:
                orb_r = math.hypot(init[2] - r_mod.SUN_X, init[3] - r_mod.SUN_Y)
                p_orbital_r[i] = orb_r
                if orb_r + init[4] < r_mod.ROTATION_LIMIT:
                    p_is_orbiting[i] = True
                    p_orbital_a[i] = math.atan2(p_y[i] - r_mod.SUN_Y, p_x[i] - r_mod.SUN_X)
        elif pid in cpath:
            path, idx = cpath[pid]
            n = min(len(path), _MAX_COMET_PATH)
            for j in range(n):
                p_cpx[i, j] = path[j][0]
                p_cpy[i, j] = path[j][1]
            p_cidx[i] = idx
            p_clen[i] = n

    id2slot = {int(p_id[i]): i for i in range(P)}
    F = len(fleets)
    f_owner = np.array([f[F_OWNER] for f in fleets], np.int32) if F else np.zeros(0, np.int32)
    f_ships = np.array([f[F_SHIPS] for f in fleets], np.int32) if F else np.zeros(0, np.int32)
    f_mask = np.ones(F, bool)
    f_target = np.full(F, -1, np.int32)
    f_arrival = np.full(F, -1, np.int32)
    for i, f in enumerate(fleets):
        h = state.fleet_hit.get(f[F_ID])
        if h and h["kind"] == "planet" and h["planet"] is not None:
            slot = id2slot.get(h["planet"])
            if slot is not None and h["turn"] is not None:
                f_target[i] = slot
                f_arrival[i] = h["turn"]

    arr = dict(
        p_owner=p_owner, p_x=p_x, p_y=p_y, p_radius=p_radius, p_ships=p_ships,
        p_prod=p_prod, p_mask=p_mask, p_is_comet=p_is_comet, p_is_orbiting=p_is_orbiting,
        p_orbital_r=p_orbital_r, p_orbital_a=p_orbital_a, p_comet_path_x=p_cpx,
        p_comet_path_y=p_cpy, p_comet_idx=p_cidx, p_comet_len=p_clen,
        f_owner=f_owner, f_ships=f_ships, f_target=f_target, f_arrival=f_arrival,
        f_mask=f_mask, step=step, av=av,
    )
    return arr, p_id


def make_agent():
    """Return a fresh per-episode Luca agent sharing cached NumPy weights."""
    box = {"mode": None, "r": None, "w": None, "state": None}

    def _run(obs, config=None):
        step = int(_get(obs, "step", 0) or 0)
        if box["state"] is None or step == 0:
            planets = _get(obs, "planets", []) or []
            owners = {int(p[P_OWNER]) for p in planets if int(p[P_OWNER]) >= 0}
            me = int(_get(obs, "player", 0) or 0)
            owners.add(me)
            is_4p = max(owners, default=1) >= 2 or len(owners) > 2
            r_mod, state_cls, weights = _load_4p() if is_4p else _load_2p()
            box["mode"] = 4 if is_4p else 2
            box["r"] = r_mod
            box["w"] = weights
            box["state"] = state_cls()

        me = int(_get(obs, "player", 0) or 0)
        box["state"].update(obs)
        arr, p_id = _obs_to_arr(obs, box["state"], box["r"])
        P = arr["p_x"].shape[0]
        if P == 0:
            return []
        launch, _, angle, ships = box["r"].decode(arr, box["w"], me)
        actions = []
        for i in range(P):
            if launch[i] and ships[i] > 0:
                actions.append([int(p_id[i]), float(angle[i]), int(ships[i])])
        return actions

    return _run


_DEFAULT = None


def agent(obs, config=None):
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = make_agent()
    return _DEFAULT(obs, config)
