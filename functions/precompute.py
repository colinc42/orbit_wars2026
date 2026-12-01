"""Precompute per-planet forecasts and exact recorded action targets for replay_memory/.

    .venv\\Scripts\\python precompute.py --workers 8            # 50-turn forecasts (replay_memory/forecast/)
    .venv\\Scripts\\python precompute.py --targets --workers 8  # action -> target_planet_id (replay_memory/action_targets/)

Already-computed games are skipped, so either mode can be safely resumed.
"""

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from numba import njit

from functions.forecast import N_BUCKETS, forecast, forecast_path, load_forecast
from functions.replay import Replay
from functions.sim import (
    LAUNCH_CLEARANCE,
    P_ID,
    P_RADIUS,
    P_X,
    P_Y,
    fleet_speed,
    make_state,
    swept_pair_hit,
)

DEFAULT_REPLAYS = ROOT / "replay_memory"
REPORT_EVERY = 10

TARGET_UNRESOLVED = -1   # invalid order, or fleet still flying when the game ended
TARGET_LOST = -2         # fleet hit the sun, left the board, or hit an expiring comet
TRUTH_MARGIN = 1e-3      # float32 recording tolerance (matches tests/test_forecast.py)


def action_targets_path(replay_root, game_file):
    """Map replay_memory/games/000/g0000042.npz -> replay_memory/action_targets/000/g0000042.npz."""
    game_file = Path(game_file)
    return Path(replay_root) / "action_targets" / game_file.parent.name / game_file.name


def load_action_targets(path):
    """Load precomputed action targets dict: {'target_planet': int16, 'target_eta': int16}."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# -----------------------------------------------------------------------------
# Fast 50-turn forecast precomputation
# -----------------------------------------------------------------------------

def forecast_game(game):
    """Forecast every state of a Replay. Returns the dict of stacked arrays."""
    n_rows = int(game.arrays["planet_n"].sum())
    n_players = game.n_players
    out = {
        "fc_incoming": np.zeros((n_rows, N_BUCKETS, n_players), dtype=np.int32),
        "fc_proj_owner": np.zeros((n_rows, N_BUCKETS), dtype=np.int8),
        "fc_proj_ships": np.zeros((n_rows, N_BUCKETS), dtype=np.int32),
        "fc_lost": np.zeros((len(game), n_players), dtype=np.int32),
        "fc_unresolved": np.zeros((len(game), n_players), dtype=np.int32),
    }
    for t in range(len(game)):
        fc = forecast(make_state(game, t), n_players)
        rows = slice(game._p[t], game._p[t + 1])
        out["fc_incoming"][rows] = fc["incoming"]
        out["fc_proj_owner"][rows] = fc["proj_owner"]
        out["fc_proj_ships"][rows] = fc["proj_ships"]
        out["fc_lost"][t] = fc["lost"]
        out["fc_unresolved"][t] = fc["unresolved"]
    return out


# -----------------------------------------------------------------------------
# Fast exact recorded-action target resolution (1 tick checked per launch)
# -----------------------------------------------------------------------------

@njit(cache=True)
def _hit_planet_on_turn(
    old_x, old_y, angle, ships,
    p_id, p_x, p_y, p_r,
    lo0, hi0, lo1, hi1,
):
    """Check one turn (state t -> t+1) for a fleet starting at (old_x, old_y).
    Returns surviving hit planet_id (>= 0), or TARGET_LOST (-2) if sun/edge/expired comet.
    """
    speed = fleet_speed(ships)
    old_pos = (old_x, old_y)
    new_pos = (old_x + math.cos(angle) * speed, old_y + math.sin(angle) * speed)

    # Try exact radius first, then +TRUTH_MARGIN to cover float32 recording quantization.
    for margin in (0.0, TRUTH_MARGIN):
        for i in range(lo0, hi0):
            pid = p_id[i]
            p0 = (float(p_x[i]), float(p_y[i]))
            # Look up planet's position in state t+1 (if absent, it was an expiring comet).
            survives = False
            p1 = p0
            for j in range(lo1, hi1):
                if p_id[j] == pid:
                    p1 = (float(p_x[j]), float(p_y[j]))
                    survives = True
                    break
            if swept_pair_hit(old_pos, new_pos, p0, p1, float(p_r[i]) + margin):
                return int(pid) if survives else TARGET_LOST
    return TARGET_LOST


@njit(cache=True)
def _resolve_all_actions(
    n_states,
    p_offsets, p_id, p_x, p_y, p_r,
    f_offsets, f_id, f_x, f_y, f_angle, f_ships,
    a_step, a_planet, a_angle, a_ships, a_valid, a_fleet,
):
    """Resolve every recorded order to (target_planet, target_eta) in one fast pass."""
    n_actions = len(a_step)
    target_planet = np.full(n_actions, TARGET_UNRESOLVED, dtype=np.int16)
    target_eta = np.full(n_actions, -1, dtype=np.int16)

    max_fid = -1
    for i in range(len(f_id)):
        if f_id[i] > max_fid:
            max_fid = f_id[i]
    for i in range(n_actions):
        if a_fleet[i] > max_fid:
            max_fid = a_fleet[i]
    if max_fid < 0:
        return target_planet, target_eta

    last_row = np.full(max_fid + 1, -1, dtype=np.int32)
    last_step = np.full(max_fid + 1, -1, dtype=np.int16)
    for t in range(n_states):
        for row in range(f_offsets[t], f_offsets[t + 1]):
            fid = f_id[row]
            last_row[fid] = row
            last_step[fid] = t

    for r in range(n_actions):
        if not a_valid[r]:
            continue
        fid = a_fleet[r]
        t_launch = a_step[r]
        if fid < 0 or t_launch >= n_states - 1:
            continue

        row = last_row[fid]
        if row >= 0:
            t_last = last_step[fid]
            if t_last >= n_states - 1:
                continue  # still flying at game end -> TARGET_UNRESOLVED
            hit = _hit_planet_on_turn(
                float(f_x[row]), float(f_y[row]), float(f_angle[row]), float(f_ships[row]),
                p_id, p_x, p_y, p_r,
                p_offsets[t_last], p_offsets[t_last + 1],
                p_offsets[t_last + 1], p_offsets[t_last + 2],
            )
            target_planet[r] = hit
            if hit >= 0:
                target_eta[r] = (t_last + 1) - t_launch
        else:
            # Fleet resolved on its very first tick (t_launch -> t_launch + 1).
            src_pid = a_planet[r]
            lo0, hi0 = p_offsets[t_launch], p_offsets[t_launch + 1]
            sx, sy, sr = 0.0, 0.0, 0.0
            found = False
            for i in range(lo0, hi0):
                if p_id[i] == src_pid:
                    sx, sy, sr = float(p_x[i]), float(p_y[i]), float(p_r[i])
                    found = True
                    break
            if not found:
                continue
            ang = float(a_angle[r])
            ox = sx + math.cos(ang) * (sr + LAUNCH_CLEARANCE)
            oy = sy + math.sin(ang) * (sr + LAUNCH_CLEARANCE)
            hit = _hit_planet_on_turn(
                ox, oy, ang, float(a_ships[r]),
                p_id, p_x, p_y, p_r,
                lo0, hi0,
                p_offsets[t_launch + 1], p_offsets[t_launch + 2],
            )
            target_planet[r] = hit
            if hit >= 0:
                target_eta[r] = 1

    return target_planet, target_eta


def resolve_game_targets(game):
    """Map every recorded order in `game` to {'target_planet': int16, 'target_eta': int16}."""
    a = game.arrays
    target_planet, target_eta = _resolve_all_actions(
        len(game),
        game._p, a["planet_id"], a["planet_x"], a["planet_y"], a["planet_radius"],
        game._f, a["fleet_id"], a["fleet_x"], a["fleet_y"], a["fleet_angle"], a["fleet_ships"],
        a["action_step"], a["action_planet"], a["action_angle"], a["action_ships"],
        a["action_valid"], a["action_fleet"],
    )
    return {"target_planet": target_planet, "target_eta": target_eta}


def _save_atomic(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def run_one_forecast(job):
    replay_root, game_file = job
    start = time.perf_counter()
    game = Replay(Path(replay_root) / game_file)
    _save_atomic(forecast_path(replay_root, game_file), forecast_game(game))
    return len(game), time.perf_counter() - start


def run_one_targets(job):
    replay_root, game_file = job
    start = time.perf_counter()
    game = Replay(Path(replay_root) / game_file)
    _save_atomic(action_targets_path(replay_root, game_file), resolve_game_targets(game))
    return len(game.arrays["action_step"]), time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_REPLAYS), help="replay memory folder")
    ap.add_argument("--games", type=int, help="only the first N games (by index)")
    ap.add_argument("--workers", type=int, default=1, help="games run in parallel")
    ap.add_argument("--targets", action="store_true", help="resolve action -> target_planet_id instead of forecasts")
    args = ap.parse_args()

    root = Path(args.root)
    rows = [json.loads(line) for line in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rows.sort(key=lambda r: r["index"])
    if args.games:
        rows = rows[: args.games]

    path_fn = action_targets_path if args.targets else forecast_path
    worker_fn = run_one_targets if args.targets else run_one_forecast
    unit = "orders" if args.targets else "states"

    todo = [(str(root), r["file"]) for r in rows if not path_fn(root, r["file"]).exists()]
    print(f"{len(rows)} games, {len(rows) - len(todo)} already done, {len(todo)} to process on {args.workers} worker(s)")
    if not todo:
        return

    # Warm up Numba JIT in main process once so workers load cached bytecode immediately.
    if args.targets and args.workers > 1:
        run_one_targets(todo[0])
        todo = todo[1:]

    started = last_report = time.time()
    done_games = done_units = 0
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for n_units, _ in pool.imap_unordered(worker_fn, todo):
                done_games, done_units = done_games + 1, done_units + n_units
                if time.time() - last_report > REPORT_EVERY:
                    last_report = time.time()
                    print(
                        f"  {done_games}/{len(todo)} games, {done_units / (last_report - started):,.0f} {unit}/s",
                        flush=True,
                    )
    else:
        for job in todo:
            n_units, seconds = worker_fn(job)
            done_games, done_units = done_games + 1, done_units + n_units
            if done_games <= 20 or time.time() - last_report > REPORT_EVERY:
                last_report = time.time()
                print(f"  {done_games}/{len(todo)} {job[1]}: {n_units} {unit} in {seconds:.2f} s", flush=True)

    elapsed = time.time() - started
    if done_units:
        print(f"Done: {done_games} games, {done_units:,} {unit} in {elapsed:.1f} s")


if __name__ == "__main__":
    main()
