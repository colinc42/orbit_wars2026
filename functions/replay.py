"""Record full Orbit Wars games to compressed .npz files and read them back.

Each .npz file holds every state (t = 0..T-1), every player order (orders at
state t produce state t+1), comet paths, and JSON metadata.

Reading example:
    game = Replay("replay_memory/games/000/g0000042.npz")
    game.planets(t)             # (n, 7) [id, owner, x, y, radius, ships, prod]
    game.fleets(t)              # (m, 7) [id, owner, x, y, angle, from_id, ships]
    game.moves(t, player)       # [[planet_id, angle, ships], ...]
    game.observation(t, player) # Kaggle-style observation dict
"""

import json
import os
import random
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
PLANET_COLUMNS = ("id", "owner", "x", "y", "radius", "ships", "prod")
FLEET_COLUMNS = ("id", "owner", "x", "y", "angle", "from", "ships")
PLANET_DTYPES = (np.int16, np.int8, np.float32, np.float32, np.float32, np.int32, np.int8)
FLEET_DTYPES = (np.int32, np.int8, np.float32, np.float32, np.float32, np.int16, np.int32)


class Recorder:
    """Collects states and actions of one FastGame as it is played."""

    def __init__(self, game):
        self.game = game
        self.n_base_planets = len(game.planets)
        self.planet_rows, self.planet_n = [], []
        self.fleet_rows, self.fleet_n = [], []
        self.scores = []
        self.action_rows = []
        self.comet_groups = []
        self._next_fleet_id = None

    def snapshot(self):
        """Record the current state (call once per state, including the final one)."""
        game = self.game
        self.planet_rows.extend(p[:] for p in game.planets)
        self.planet_n.append(len(game.planets))
        self.fleet_rows.extend(f[:] for f in game.fleets)
        self.fleet_n.append(len(game.fleets))
        self.scores.append(game.scores())
        for group in game.shared.comets:
            if group["path_index"] == 0:
                self.comet_groups.append(
                    {"first_step": game.step_count, "ids": list(group["planet_ids"]), "paths": group["paths"]}
                )

    def record_actions(self, actions):
        """Record player orders about to be passed to game.step, mirroring engine validity checks."""
        game = self.game
        holdings = {p[0]: [p[1], p[5]] for p in game.planets}
        next_id = game.shared.next_fleet_id
        for player, moves in enumerate(actions):
            for move in moves or []:
                if len(move) != 3:
                    continue
                pid, angle, ships = move[0], float(move[1]), int(move[2])
                slot = holdings.get(pid)
                valid = slot is not None and slot[0] == player and 0 < ships <= slot[1]
                fleet_id = -1
                if valid:
                    slot[1] -= ships
                    fleet_id = next_id
                    next_id += 1
                self.action_rows.append((game.step_count, player, pid, angle, ships, valid, fleet_id))
        self._next_fleet_id = next_id

    def check(self):
        """Verify after game.step that the engine launched the exact expected fleets."""
        if self.game.shared.next_fleet_id != self._next_fleet_id:
            raise RuntimeError("Recorder and game disagree about which orders were valid")

    def arrays(self, meta):
        out = {"meta": np.array(json.dumps(meta))}
        planets = np.array(self.planet_rows, dtype=np.float64).reshape(-1, 7)
        fleets = np.array(self.fleet_rows, dtype=np.float64).reshape(-1, 7)
        for i, (name, dtype) in enumerate(zip(PLANET_COLUMNS, PLANET_DTYPES)):
            out[f"planet_{name}"] = planets[:, i].astype(dtype)
        out["planet_is_comet"] = out["planet_id"] >= self.n_base_planets
        out["planet_n"] = np.array(self.planet_n, dtype=np.int16)

        for i, (name, dtype) in enumerate(zip(FLEET_COLUMNS, FLEET_DTYPES)):
            out[f"fleet_{name}"] = fleets[:, i].astype(dtype)
        out["fleet_n"] = np.array(self.fleet_n, dtype=np.int32)
        out["score"] = np.array(self.scores, dtype=np.int32)

        a = self.action_rows
        out["action_step"] = np.array([r[0] for r in a], dtype=np.int16)
        out["action_player"] = np.array([r[1] for r in a], dtype=np.int8)
        out["action_planet"] = np.array([r[2] for r in a], dtype=np.int16)
        out["action_angle"] = np.array([r[3] for r in a], dtype=np.float64)
        out["action_ships"] = np.array([r[4] for r in a], dtype=np.int32)
        out["action_valid"] = np.array([r[5] for r in a], dtype=bool)
        out["action_fleet"] = np.array([r[6] for r in a], dtype=np.int32)

        g = self.comet_groups
        longest = max((len(c["paths"][0]) for c in g), default=0)
        paths = np.full((len(g), 4, longest, 2), np.nan, dtype=np.float32)
        for i, c in enumerate(g):
            for k, path in enumerate(c["paths"]):
                paths[i, k, : len(path)] = path
        out["comet_first_step"] = np.array([c["first_step"] for c in g], dtype=np.int16)
        out["comet_ids"] = np.array([c["ids"] for c in g], dtype=np.int16).reshape(-1, 4)
        out["comet_path_len"] = np.array([len(c["paths"][0]) for c in g], dtype=np.int16)
        out["comet_paths"] = paths
        return out


def scramble_start(game, rng):
    """Replace the opening with a random mid-game position (call before turn 0)."""
    n = game.n_players
    developed = rng.uniform(0.15, 0.9)
    strength = [rng.uniform(0.3, 1.0) for _ in range(n)]
    for p in game.planets:
        if p[1] != -1:
            p[5] = rng.randint(5, 150)
        elif rng.random() < developed:
            p[1] = rng.choices(range(n), weights=strength)[0]
            p[5] = max(1, min(500, int(rng.lognormvariate(3.0, 1.0) * strength[p[1]])))


def play_and_record(agent_names, callables, seed, noise=None, start="standard", source="recorded", extra_meta=None):
    """Play one full game with arbitrary callables and return `(arrays, meta, rewards, step_count)`.

    Works with any mix of neural agents (`planner`, `reactive`), Kaggle competitors
    (`subham_v14`, `neekhil_v2`, ...), scripted bots, and self-play.
    """
    from functions.fastsim import FastGame
    from functions.scripted import noisy

    noise = list(noise) if noise is not None else [0.0] * len(callables)
    random.seed(seed)
    game = FastGame(len(callables), seed=seed)
    if start == "scrambled":
        scramble_start(game, random.Random(f"scramble-{seed}"))
    elif start != "standard":
        raise ValueError(f"Unknown start {start!r}")

    players = []
    for i, (fn, eps) in enumerate(zip(callables, noise)):
        if hasattr(fn, "reset"):
            try:
                fn.reset(seed=seed + i)
            except TypeError:
                fn.reset()
        players.append(noisy(fn, eps, f"noise-{seed}-{i}") if eps > 0 else fn)

    recorder = Recorder(game)
    config = game.env.configuration
    while True:
        recorder.snapshot()
        if game.done:
            break
        actions = [player(game.observation(i), config) for i, player in enumerate(players)]
        recorder.record_actions(actions)
        game.step(actions)
        recorder.check()

    scores = game.scores()
    best = max(scores)
    meta = {
        "format_version": FORMAT_VERSION,
        "seed": seed,
        "n_players": game.n_players,
        "agents": list(agent_names),
        "noise": noise,
        "start": start,
        "source": source,
        "n_states": game.step_count + 1,
        "n_base_planets": recorder.n_base_planets,
        "angular_velocity": game.shared.angular_velocity,
        "episode_steps": config.episodeSteps,
        "ship_speed": config.shipSpeed,
        "comet_speed": config.cometSpeed,
        "rewards": game.rewards,
        "final_scores": scores,
        "winner": scores.index(best) if best > 0 and scores.count(best) == 1 else -1,
    }
    if extra_meta:
        meta.update(extra_meta)
    return recorder.arrays(meta), meta, game.rewards, game.step_count


def play_recorded(agents, seed, noise=None, start="standard"):
    """Play one full game from agent spec names and return its .npz array dict."""
    from functions.fastsim import as_callable

    callables = [as_callable(spec) for spec in agents]
    arrays, _, _, _ = play_and_record(agents, callables, seed, noise=noise, start=start, source="scripted")
    return arrays


def next_replay_index(replay_root):
    """Return max existing game index in `index.jsonl` + 1 (0 if empty)."""
    index_file = Path(replay_root) / "index.jsonl"
    if not index_file.exists():
        return 0
    max_idx = -1
    with open(index_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                idx = json.loads(line).get("index", -1)
                if idx > max_idx:
                    max_idx = idx
    return max_idx + 1


def replay_game_path(replay_root, index):
    return Path(replay_root) / "games" / f"{index // 1000:03d}" / f"g{index:07d}.npz"


def append_replay(replay_root, arrays, index=None, precompute_now=True):
    """Append one recorded game to `replay_memory/`, updating `index.jsonl` and optionally
    precomputing its forecast + action targets immediately so it is ready for training.

    Returns the index row dict written to `index.jsonl`.
    """
    root = Path(replay_root)
    root.mkdir(parents=True, exist_ok=True)
    if index is None:
        index = next_replay_index(root)

    path = replay_game_path(root, index)
    size = save_replay(path, arrays)
    meta = json.loads(str(arrays["meta"]))
    rel_file = path.relative_to(root).as_posix()

    if precompute_now:
        from functions.forecast import forecast_path
        from functions.precompute import _save_atomic, action_targets_path, forecast_game, resolve_game_targets

        game = Replay(path)
        _save_atomic(forecast_path(root, rel_file), forecast_game(game))
        _save_atomic(action_targets_path(root, rel_file), resolve_game_targets(game))

    row = {
        "index": index,
        "seed": meta["seed"],
        "agents": meta["agents"],
        "noise": meta.get("noise", [0.0] * meta["n_players"]),
        "start": meta.get("start", "standard"),
        "source": meta.get("source", "recorded"),
        "file": rel_file,
        "bytes": size,
        "n_states": meta["n_states"],
        "orders": int(len(arrays["action_step"])),
        "rewards": meta["rewards"],
        "final_scores": meta["final_scores"],
        "winner": meta["winner"],
    }
    with open(root / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row


def save_replay(path, arrays):
    """Write atomically so an interrupted run never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
    return path.stat().st_size


class Replay:
    """One recorded game loaded into memory."""

    def __init__(self, path):
        with np.load(path) as z:
            self.arrays = {k: z[k] for k in z.files}
        self.meta = json.loads(str(self.arrays.pop("meta")))
        self.n_players = self.meta["n_players"]
        a = self.arrays
        self._p = np.concatenate([[0], np.cumsum(a["planet_n"], dtype=np.int64)])
        self._f = np.concatenate([[0], np.cumsum(a["fleet_n"], dtype=np.int64)])
        self._a = np.searchsorted(a["action_step"], np.arange(len(a["planet_n"]) + 1))

    def __len__(self):
        return len(self.arrays["planet_n"])

    def _table(self, prefix, columns, lo, hi):
        return np.stack([self.arrays[f"{prefix}_{c}"][lo:hi].astype(np.float64) for c in columns], axis=1)

    def planets(self, t):
        """(n, 7) float64 rows [id, owner, x, y, radius, ships, prod]."""
        return self._table("planet", PLANET_COLUMNS, self._p[t], self._p[t + 1])

    def fleets(self, t):
        """(m, 7) float64 rows [id, owner, x, y, angle, from_planet_id, ships]."""
        return self._table("fleet", FLEET_COLUMNS, self._f[t], self._f[t + 1])

    def action_rows(self, t):
        """Slice into action_* arrays for orders issued at state t."""
        return slice(self._a[t], self._a[t + 1])

    def moves(self, t, player):
        """Orders sent by `player` at state t: [[planet_id, angle, ships], ...]."""
        a, rows = self.arrays, self.action_rows(t)
        return [
            [int(pid), float(angle), int(ships)]
            for who, pid, angle, ships in zip(
                a["action_player"][rows], a["action_planet"][rows], a["action_angle"][rows], a["action_ships"][rows]
            )
            if who == player
        ]

    def comets(self, t):
        """Active comet groups at state t in Kaggle observation format."""
        a = self.arrays
        groups = []
        for g, first in enumerate(a["comet_first_step"]):
            length = int(a["comet_path_len"][g])
            if first <= t < first + length:
                groups.append(
                    {
                        "planet_ids": a["comet_ids"][g].tolist(),
                        "paths": a["comet_paths"][g, :, :length].astype(np.float64).tolist(),
                        "path_index": int(t - first),
                    }
                )
        return groups

    def observation(self, t, player=0):
        """State t as a Kaggle-style observation dict for `player`."""
        a = self.arrays
        lo, hi = self._p[t], self._p[t + 1]
        planets = [
            [int(i), int(o), float(x), float(y), float(r), int(s), int(p)]
            for i, o, x, y, r, s, p in zip(*(a[f"planet_{c}"][lo:hi] for c in PLANET_COLUMNS))
        ]
        lo, hi = self._f[t], self._f[t + 1]
        fleets = [
            [int(i), int(o), float(x), float(y), float(ang), int(src), int(s)]
            for i, o, x, y, ang, src, s in zip(*(a[f"fleet_{c}"][lo:hi] for c in FLEET_COLUMNS))
        ]
        comets = self.comets(t)
        return {
            "player": player,
            "step": t,
            "angular_velocity": self.meta["angular_velocity"],
            "planets": planets,
            "fleets": fleets,
            "comets": comets,
            "comet_planet_ids": [pid for group in comets for pid in group["planet_ids"]],
        }


def iter_replays(root):
    """Yield every Replay under `root` in game order."""
    for path in sorted(Path(root).rglob("g*.npz")):
        yield Replay(path)
