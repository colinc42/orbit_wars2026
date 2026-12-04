"""Download and import public high-level Kaggle Orbit Wars replays into replay_memory/.

Downloads an open competition archive from Hugging Face (`dnarso/orbit-wars`, e.g.
`6-17.zip` containing real June 17, 2026 top-10% Kaggle ladder episodes), converts
each valid episode JSON into our compact `.npz` `Replay` format, appends it to
`replay_memory/index.jsonl`, deletes the temporary `.zip`, and runs `precompute.py`
(forecasts + action targets) on the newly imported games.

Respects a strict `--max-gb` cap (default 1.0 GB) so disk usage stays bounded.

Examples:
  .venv\\Scripts\\python functions\\import_kaggle_replays.py --max-games 1500 --max-gb 1.0 --workers 8
  .venv\\Scripts\\python functions\\import_kaggle_replays.py --local-zip path/to/episodes.zip --max-games 500
"""

import argparse
import json
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from huggingface_hub import hf_hub_download

from functions.forecast import forecast_path
from functions.precompute import _save_atomic, action_targets_path, forecast_game, resolve_game_targets
from functions.replay import (
    FLEET_COLUMNS,
    FLEET_DTYPES,
    FORMAT_VERSION,
    PLANET_COLUMNS,
    PLANET_DTYPES,
    Replay,
    next_replay_index,
    replay_game_path,
    save_replay,
)

DEFAULT_REPLAYS = ROOT / "replay_memory"
DEFAULT_HF_REPO = "dnarso/orbit-wars"
DEFAULT_HF_FILE = "6-17.zip"


def convert_kaggle_episode(ep, source="kaggle_top10"):
    """Convert one Kaggle Environments Orbit Wars JSON episode dict -> our `.npz` array dict.

    Validates every order's legality and `next_fleet_id` against the recorded states,
    matching `Recorder.arrays` bit-for-bit. Returns `(arrays, meta)` or raises ValueError
    if the episode is incomplete/malformed.
    """
    steps = ep.get("steps") or []
    if len(steps) < 3:
        raise ValueError("episode too short")

    n_players = len(steps[0])
    if n_players not in (2, 4):
        raise ValueError(f"unsupported player count {n_players}")

    cfg = ep.get("configuration") or {}
    obs0 = steps[0][0]["observation"]
    n_base_planets = len(obs0.get("planets") or [])
    if n_base_planets < 4:
        raise ValueError("missing planets in step 0")

    planet_rows, planet_n = [], []
    fleet_rows, fleet_n = [], []
    scores = []
    action_rows = []
    comet_groups = []
    seen_comet_first = set()

    for t, step_agents in enumerate(steps):
        obs = step_agents[0]["observation"]
        planets = obs.get("planets") or []
        fleets = obs.get("fleets") or []

        planet_rows.extend(p[:7] for p in planets)
        planet_n.append(len(planets))
        fleet_rows.extend(f[:7] for f in fleets)
        fleet_n.append(len(fleets))

        sc = [0] * n_players
        for p in planets:
            if p[1] != -1 and 0 <= p[1] < n_players:
                sc[p[1]] += int(p[5])
        for f in fleets:
            if 0 <= f[1] < n_players:
                sc[f[1]] += int(f[6])
        scores.append(sc)

        for group in obs.get("comets") or []:
            if group.get("path_index") == 0:
                key = (t, tuple(group["planet_ids"]))
                if key not in seen_comet_first:
                    seen_comet_first.add(key)
                    comet_groups.append(
                        {
                            "first_step": t,
                            "ids": list(group["planet_ids"]),
                            "paths": group["paths"],
                        }
                    )

        # In Kaggle Environments JSON, steps[t+1][player]["action"] is the action taken after state t.
        if t + 1 < len(steps):
            holdings = {int(p[0]): [int(p[1]), int(p[5])] for p in planets}
            next_id = int(obs.get("next_fleet_id", 0))
            for player in range(n_players):
                moves = steps[t + 1][player].get("action") or []
                if not isinstance(moves, list):
                    continue
                for move in moves:
                    if not isinstance(move, (list, tuple)) or len(move) != 3:
                        continue
                    try:
                        pid, angle, ships = int(move[0]), float(move[1]), int(move[2])
                    except (TypeError, ValueError):
                        continue
                    slot = holdings.get(pid)
                    valid = slot is not None and slot[0] == player and 0 < ships <= slot[1]
                    fleet_id = -1
                    if valid:
                        slot[1] -= ships
                        fleet_id = next_id
                        next_id += 1
                    action_rows.append((t, player, pid, angle, ships, valid, fleet_id))

            expected_next = steps[t + 1][0]["observation"].get("next_fleet_id")
            if expected_next is not None and int(expected_next) != next_id:
                raise ValueError(f"next_fleet_id mismatch at step {t}: expected {expected_next}, got {next_id}")

    final_scores = scores[-1]
    best = max(final_scores)
    raw_rewards = ep.get("rewards")
    if isinstance(raw_rewards, list) and len(raw_rewards) == n_players and all(r is not None for r in raw_rewards):
        rewards = [1 if r > 0 else -1 for r in raw_rewards]
    else:
        rewards = [1 if (s == best and best > 0) else -1 for s in final_scores]

    info = ep.get("info") or {}
    team_names = info.get("TeamNames") or [f"player_{i}" for i in range(n_players)]
    meta = {
        "format_version": FORMAT_VERSION,
        "seed": int(cfg.get("seed", ep.get("id", 0)) or 0),
        "n_players": n_players,
        "agents": ["kaggle-top10"] * n_players,
        "team_names": list(team_names),
        "episode_id": ep.get("id"),
        "noise": [0.0] * n_players,
        "start": "standard",
        "source": source,
        "n_states": len(steps),
        "n_base_planets": n_base_planets,
        "angular_velocity": float(obs0.get("angular_velocity", 0.0)),
        "episode_steps": int(cfg.get("episodeSteps", 500)),
        "ship_speed": float(cfg.get("shipSpeed", 6.0)),
        "comet_speed": float(cfg.get("cometSpeed", 4.0)),
        "rewards": rewards,
        "final_scores": final_scores,
        "winner": final_scores.index(best) if best > 0 and final_scores.count(best) == 1 else -1,
    }

    out = {"meta": np.array(json.dumps(meta))}
    planets_arr = np.array(planet_rows, dtype=np.float64).reshape(-1, 7)
    fleets_arr = np.array(fleet_rows, dtype=np.float64).reshape(-1, 7)
    for i, (name, dtype) in enumerate(zip(PLANET_COLUMNS, PLANET_DTYPES)):
        out[f"planet_{name}"] = planets_arr[:, i].astype(dtype)
    out["planet_is_comet"] = out["planet_id"] >= n_base_planets
    out["planet_n"] = np.array(planet_n, dtype=np.int16)

    for i, (name, dtype) in enumerate(zip(FLEET_COLUMNS, FLEET_DTYPES)):
        out[f"fleet_{name}"] = fleets_arr[:, i].astype(dtype)
    out["fleet_n"] = np.array(fleet_n, dtype=np.int32)
    out["score"] = np.array(scores, dtype=np.int32)

    out["action_step"] = np.array([r[0] for r in action_rows], dtype=np.int16)
    out["action_player"] = np.array([r[1] for r in action_rows], dtype=np.int8)
    out["action_planet"] = np.array([r[2] for r in action_rows], dtype=np.int16)
    out["action_angle"] = np.array([r[3] for r in action_rows], dtype=np.float64)
    out["action_ships"] = np.array([r[4] for r in action_rows], dtype=np.int32)
    out["action_valid"] = np.array([r[5] for r in action_rows], dtype=bool)
    out["action_fleet"] = np.array([r[6] for r in action_rows], dtype=np.int32)

    longest = max((len(c["paths"][0]) for c in comet_groups), default=0)
    paths = np.full((len(comet_groups), 4, longest, 2), np.nan, dtype=np.float32)
    for i, c in enumerate(comet_groups):
        for k, path in enumerate(c["paths"][:4]):
            paths[i, k, : len(path)] = path
    out["comet_first_step"] = np.array([c["first_step"] for c in comet_groups], dtype=np.int16)
    out["comet_ids"] = np.array([c["ids"][:4] for c in comet_groups], dtype=np.int16).reshape(-1, 4)
    out["comet_path_len"] = np.array([len(c["paths"][0]) for c in comet_groups], dtype=np.int16)
    out["comet_paths"] = paths
    return out, meta


def _precompute_one(job):
    root_str, rel_file = job
    root = Path(root_str)
    game = Replay(root / rel_file)
    fc_path = forecast_path(root, rel_file)
    if not fc_path.exists():
        _save_atomic(fc_path, forecast_game(game))
    at_path = action_targets_path(root, rel_file)
    if not at_path.exists():
        _save_atomic(at_path, resolve_game_targets(game))
    fc_size = fc_path.stat().st_size if fc_path.exists() else 0
    at_size = at_path.stat().st_size if at_path.exists() else 0
    return len(game), fc_size + at_size


def existing_episode_ids(replay_root):
    """Collect already-imported Kaggle episode_ids from index.jsonl so re-runs skip duplicates."""
    index_file = Path(replay_root) / "index.jsonl"
    seen = set()
    if index_file.exists():
        for line in index_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                eid = json.loads(line).get("episode_id")
                if eid is not None:
                    seen.add(eid)
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Hugging Face dataset repo")
    ap.add_argument("--hf-file", default=DEFAULT_HF_FILE, help="zip archive filename inside the HF dataset")
    ap.add_argument("--local-zip", help="optional path to an already-downloaded zip of Kaggle JSON episodes")
    ap.add_argument("--out", default=str(DEFAULT_REPLAYS), help="replay_memory root folder")
    ap.add_argument("--max-games", type=int, default=1500, help="maximum episodes to import")
    ap.add_argument("--max-gb", type=float, default=1.0, help="hard limit on added replay + forecast bytes (GB)")
    ap.add_argument("--workers", type=int, default=6, help="parallel workers for forecast & action-target precomputation")
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded temporary zip instead of deleting it")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    downloaded_temp = None
    if args.local_zip:
        zip_path = Path(args.local_zip)
    else:
        tmp_dir = out_root / "_tmp_import"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {args.hf_repo}/{args.hf_file} ...", flush=True)
        downloaded_temp = Path(
            hf_hub_download(
                repo_id=args.hf_repo,
                filename=args.hf_file,
                repo_type="dataset",
                local_dir=str(tmp_dir),
            )
        )
        zip_path = downloaded_temp

    seen_ids = existing_episode_ids(out_root)
    next_idx = next_replay_index(out_root)
    # Reserve ~35% of the max-gb budget for forecast + action_targets sidecars
    game_budget = int(args.max_gb * 0.65 * 1024**3)
    imported_files = []
    added_game_bytes = 0
    skipped = failed = 0
    started = time.time()

    try:
        with zipfile.ZipFile(zip_path, "r") as zf, open(out_root / "index.jsonl", "a", encoding="utf-8") as idx_f:
            members = [n for n in zf.namelist() if n.endswith(".json") and not n.endswith("_metadata.json")]
            print(
                f"Archive has {len(members):,} JSON episodes; importing up to {args.max_games} "
                f"(cap {args.max_gb:g} GB, start_index={next_idx})...",
                flush=True,
            )
            for name in members:
                if len(imported_files) >= args.max_games or added_game_bytes >= game_budget:
                    break
                try:
                    ep = json.loads(zf.read(name))
                    eid = ep.get("id")
                    if eid is not None and eid in seen_ids:
                        skipped += 1
                        continue
                    arrays, meta = convert_kaggle_episode(ep, source="kaggle_top10")
                except Exception:
                    failed += 1
                    continue

                path = replay_game_path(out_root, next_idx)
                size = save_replay(path, arrays)
                rel_file = path.relative_to(out_root).as_posix()
                row = {
                    "index": next_idx,
                    "seed": meta["seed"],
                    "agents": meta["agents"],
                    "team_names": meta["team_names"],
                    "episode_id": meta["episode_id"],
                    "noise": meta["noise"],
                    "start": meta["start"],
                    "source": meta["source"],
                    "file": rel_file,
                    "bytes": size,
                    "n_states": meta["n_states"],
                    "orders": int(len(arrays["action_step"])),
                    "rewards": meta["rewards"],
                    "final_scores": meta["final_scores"],
                    "winner": meta["winner"],
                }
                idx_f.write(json.dumps(row) + "\n")
                idx_f.flush()
                if eid is not None:
                    seen_ids.add(eid)
                imported_files.append(rel_file)
                added_game_bytes += size
                next_idx += 1

                if len(imported_files) % 100 == 0:
                    print(
                        f"  converted {len(imported_files):4d}/{args.max_games} games "
                        f"({added_game_bytes / 1024**2:.1f} MB, failed={failed}, {time.time() - started:.1f}s)",
                        flush=True,
                    )
    finally:
        if downloaded_temp is not None and not args.keep_zip:
            try:
                downloaded_temp.unlink(missing_ok=True)
                # Also remove HF download metadata folder if present
                tmp_dir = out_root / "_tmp_import"
                if tmp_dir.exists():
                    import shutil
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            except OSError:
                pass

    print(
        f"Converted {len(imported_files)} Kaggle episodes ({added_game_bytes / 1024**2:.1f} MB, "
        f"skipped={skipped}, failed={failed}) in {time.time() - started:.1f}s.",
        flush=True,
    )

    if imported_files:
        print(f"Precomputing forecasts & action targets on {args.workers} workers...", flush=True)
        t_pc = time.time()
        jobs = [(str(out_root), rf) for rf in imported_files]
        # Warm up Numba JIT once before spawning pool
        n_states_0, side_bytes = _precompute_one(jobs[0])
        done_states = n_states_0
        done_games = 1
        if len(jobs) > 1:
            with Pool(args.workers) as pool:
                for n_st, sb in pool.imap_unordered(_precompute_one, jobs[1:]):
                    done_games += 1
                    done_states += n_st
                    side_bytes += sb
                    if done_games % 100 == 0 or done_games == len(jobs):
                        print(
                            f"  precomputed {done_games:4d}/{len(jobs)} games "
                            f"({done_states:,} states, +{(added_game_bytes + side_bytes) / 1024**2:.1f} MB total, "
                            f"{time.time() - t_pc:.1f}s)",
                            flush=True,
                        )
        total_mb = (added_game_bytes + side_bytes) / 1024**2
        print(f"All done! Total disk added: {total_mb:.1f} MB ({total_mb / 1024:.2f} GB) for {done_games} high-level games.")


if __name__ == "__main__":
    main()
