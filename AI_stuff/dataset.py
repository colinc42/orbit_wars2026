"""Training samples from the replay memory: one player's view of one state.

A sample is (game, t, player) turned into fixed-size arrays:

  planets       [44, 146] float32   planet tokens (features.planet_tokens)
  pmask         [44] bool           True for real planets
  global        [20] float32        global token (features.global_token)
  win           float32             1 if this player won the game, else 0
  future_share  float32             this player's share of all ships SHARE_AHEAD turns
                                    later (or at the last state, if the game ends sooner)
  grid_future   [4, 4, 4] float32   coarse ship distribution GRID_AHEAD turns later (see
                                    ship_distribution); sums to 1
  grid_now      [4, 4, 4] float32   the same at state t (for a "nothing changes" baseline)

Every sample has the same shapes, so a batch is just np.stack; there is no
padding of fleets and no fleet mask. Games are split by index: index % 10 == 0
is validation, the rest is training.

    from torch.utils.data import DataLoader
    loader = DataLoader(ForecastDataset("replay_memory", "train"), batch_size=256,
                        collate_fn=collate, num_workers=4)
    batch = next(iter(loader))     # dict of tensors, each with a leading batch dimension
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from AI_stuff.features import (CENTER, F_OWNER, F_SHIPS, F_X, F_Y, N_PLAYER_CLASSES, P_OWNER, P_SHIPS, P_X, P_Y,
                      game_turns, global_token, owner_classes, planet_tokens, rotate_quarter_turns)
from precompute import forecast_path, load_forecast
from AI_stuff.replay import Replay
from AI_stuff.sim import BOARD_SIZE, make_state

VALIDATION_EVERY = 10    # index % 10 == 0 -> validation
POOL_SIZE = 64           # games each DataLoader worker keeps in memory (~1.2 MB each)
SAMPLES_PER_GAME = 128   # samples a game gives (on average) before it is swapped for a new one
SHARE_AHEAD = 50         # turns ahead for the future_share target
GRID_N = 4               # the ship distribution is on a GRID_N x GRID_N grid over the board
GRID_AHEAD = 10          # turns ahead for the grid_future target (0 = describe the current state)


def ship_distribution(game, t, player, turns):
    """[4, GRID_N, GRID_N] float32: share of all ships at state t of a Replay, per owner class
    (me, enemy +1, +2, +3) and grid cell, from `player`'s point of view.

    Counts ships on planets (at the planet's centre) and in fleets (at their position);
    neutral planets are left out. The board is rotated like the planet tokens, so my start
    is in the top-right. grid[c, row, col]: row 0 is the bottom strip (small y), col 0 the
    left strip (small x). Sums to 1 (all zeros if nobody has a ship).
    """
    planets, fleets = game.planets(t), game.fleets(t)
    planets = planets[planets[:, P_OWNER] >= 0]
    owner = np.concatenate([planets[:, P_OWNER], fleets[:, F_OWNER]])
    x = np.concatenate([planets[:, P_X], fleets[:, F_X]])
    y = np.concatenate([planets[:, P_Y], fleets[:, F_Y]])
    ships = np.concatenate([planets[:, P_SHIPS], fleets[:, F_SHIPS]])

    dx, dy = rotate_quarter_turns(x - CENTER, y - CENTER, turns[player])
    col = np.clip(((dx + CENTER) * GRID_N / BOARD_SIZE).astype(np.int64), 0, GRID_N - 1)
    row = np.clip(((dy + CENTER) * GRID_N / BOARD_SIZE).astype(np.int64), 0, GRID_N - 1)
    cls = owner_classes(owner, player, turns) - 1
    grid = np.bincount((cls * GRID_N + row) * GRID_N + col, ships, minlength=N_PLAYER_CLASSES * GRID_N * GRID_N)
    grid = grid.reshape(N_PLAYER_CLASSES, GRID_N, GRID_N).astype(np.float32)
    total = grid.sum()
    return grid / total if total > 0 else grid


def split_games(replay_root, split):
    """Game files of a split ('train' or 'validation') that have a forecast file."""
    root = Path(replay_root)
    rows = [json.loads(line) for line in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if line]
    want_validation = split == "validation"
    return [
        r["file"] for r in sorted(rows, key=lambda r: r["index"])
        if (r["index"] % VALIDATION_EVERY == 0) == want_validation and forecast_path(root, r["file"]).exists()
    ]


def make_sample(game, fc, t, player):
    """The arrays of one sample (see the module docstring)."""
    planets, pmask, _ = planet_tokens(game, fc, t, player, state=make_state(game, t))
    score = game.arrays["score"][min(t + SHARE_AHEAD, len(game) - 1)]
    turns = game_turns(game)
    return {
        "grid_future": ship_distribution(game, min(t + GRID_AHEAD, len(game) - 1), player, turns),
        "grid_now": ship_distribution(game, t, player, turns),
        "planets": planets,
        "pmask": pmask,
        "global": global_token(game, fc, t, player),
        "win": np.float32(game.meta["rewards"][player] == 1),
        "future_share": np.float32(score[player] / max(score.sum(), 1)),
    }


def collate(samples):
    """List of samples -> dict of tensors, stacked along a new first (batch) axis."""
    return {key: torch.from_numpy(np.stack([s[key] for s in samples])) for key in samples[0]}  # shape: planets [B, 44, 146], pmask [B, 44] bool, global [B, 20], win [B], future_share [B], grid_future [B, 4, 4, 4], grid_now [B, 4, 4, 4]


class ForecastDataset(IterableDataset):
    """An endless stream of shuffled samples, drawn from a pool of games held in memory.

    Each worker keeps POOL_SIZE games loaded. Every sample comes from a random game of
    the pool, at a random (t, player), and is built only when it is needed. A game is
    swapped for a newly read one after it has given its share of samples
    (SAMPLES_PER_GAME on average; the first pool's shares are staggered so the swaps
    don't all happen at once). Reading a game is the slow part, so one read now pays
    for many samples, while consecutive samples still come from many different games.
    With several DataLoader workers, each worker reads games from its own share of the
    list. Memory per worker is about POOL_SIZE x 1.2 MB.
    """

    def __init__(self, replay_root, split="train", pool_size=POOL_SIZE,
                 samples_per_game=SAMPLES_PER_GAME, seed=0):
        self.root = Path(replay_root)
        self.files = split_games(self.root, split)
        if not self.files:
            raise ValueError(f"no {split} games with a forecast under {self.root} (run precompute.py)")
        self.pool_size = pool_size
        self.samples_per_game = samples_per_game
        self.seed = seed

    def load_game(self, game_file):
        """(Replay, forecast arrays), with the forecast's ship counts as int16 when they fit."""
        game = Replay(self.root / game_file)
        fc = load_forecast(forecast_path(self.root, game_file))
        for key, values in fc.items():
            if values.dtype == np.int32 and np.abs(values).max(initial=0) <= np.iinfo(np.int16).max:
                fc[key] = values.astype(np.int16)
        return game, fc

    def __iter__(self):
        worker = get_worker_info()
        worker_id, n_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = random.Random(f"{self.seed}-{worker_id}")
        files = self.files[worker_id::n_workers] or self.files

        # pool[i] = [game, forecast, samples it still gives]
        pool = [[*self.load_game(rng.choice(files)), rng.randint(1, self.samples_per_game)]
                for _ in range(self.pool_size)]
        while True:
            entry = pool[rng.randrange(len(pool))]
            game, fc, _ = entry
            yield make_sample(game, fc, rng.randrange(len(game)), rng.randrange(game.n_players))
            entry[2] -= 1
            if entry[2] == 0:
                entry[:] = [*self.load_game(rng.choice(files)), self.samples_per_game]
