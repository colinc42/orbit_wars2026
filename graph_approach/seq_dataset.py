"""Streaming consecutive-turn trajectory windows for temporal LGN-V1 training.

Reuses replay loading, split filtering, feature packing, and action-target
extraction from the root `dataset.py` and `features.py`.

`TrajectoryDataset` yields contiguous `W`-turn windows `(t0, t0+1, ..., t0+W-1)`
for one player's canonical view, including `pids (W, 44)` so `LGNV1GraphEncoder`
can align H^(t-1) -> H^(t) across comet spawns and expirations:

  planets       (W, 44, 146) float32   planet tokens per turn
  pmask         (W, 44) bool           real planet mask per turn
  pids          (W, 44) int32          planet IDs (-1 for padding)
  global        (W, 20) float32        global summary per turn
  win           (W,) float32           1.0 if this player won
  future_share  (W,) float32           ship share SHARE_AHEAD turns later
  owned_mask    (W, 44) bool           owned planets with ships > 0
  launched      (W, 44) float32        1.0 if this planet launched on turn t
  launch_frac   (W, 44) float32        fraction of garrison launched
  target_slot   (W, 44) int64          [when include_targets=True] hit slot or -1

When `td_horizons` is set (e.g. `(10,)`), also includes a second `W`-turn window
ending at `t_next = min(t_end + h, T - 1)` for warmed-up TD critic training:
  next_planets  (W, 44, 146) float32
  next_pmask    (W, 44) bool
  next_pids     (W, 44) int32
  next_global   (W, 20) float32
  dt            () float32             actual turn gap `t_next - t_end`
  done          () float32             1.0 if `t_end + h >= T - 1`
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from functions.dataset import (
    POOL_SIZE,
    SAMPLES_PER_GAME,
    SHARE_AHEAD,
    _eligible_entries,
    _launch_targets,
    _load_game_bundle,
)
from functions.features import global_token, planet_tokens
from functions.sim import make_state


def _window_steps(t_end, window, n_states):
    """Return `window` consecutive state indices ending at `t_end`, clamped to `[0, n_states - 1]`."""
    t_end = min(max(int(t_end), 0), n_states - 1)
    start = t_end - window + 1
    return [min(max(t, 0), n_states - 1) for t in range(start, t_end + 1)]


def make_window_sample(game, fc, steps, player, action_targets=None):
    """Pack a sequence of `W = len(steps)` turns for `(game, player)` into stacked NumPy arrays."""
    W = len(steps)
    T_total = len(game)
    win_val = np.float32(game.meta["rewards"][player] == 1)
    tgt_arr = action_targets["target_planet"] if action_targets is not None else None
    scores = game.arrays["score"]

    planets_list, pmask_list, pids_list, glob_list = [], [], [], []
    share_list, owned_list, launched_list, frac_list, target_list = [], [], [], [], []

    for t in steps:
        state = make_state(game, t)
        planets, pmask, pids = planet_tokens(game, fc, t, player, state=state)
        glob = global_token(game, fc, t, player)
        sc = scores[min(t + SHARE_AHEAD, T_total - 1)]
        owned, launched, frac, target_slot = _launch_targets(game, t, player, pids, state["planets"], tgt_arr)

        planets_list.append(planets)
        pmask_list.append(pmask)
        pids_list.append(pids)
        glob_list.append(glob)
        share_list.append(np.float32(sc[player] / max(sc.sum(), 1)))
        owned_list.append(owned)
        launched_list.append(launched)
        frac_list.append(frac)
        if action_targets is not None:
            target_list.append(target_slot)

    sample = {
        "planets": np.stack(planets_list, axis=0),                                 # (W, 44, 146) float32
        "pmask": np.stack(pmask_list, axis=0),                                     # (W, 44) bool
        "pids": np.stack(pids_list, axis=0),                                       # (W, 44) int32
        "global": np.stack(glob_list, axis=0),                                     # (W, 20) float32
        "win": np.full(W, win_val, dtype=np.float32),                              # (W,) float32
        "future_share": np.asarray(share_list, dtype=np.float32),                  # (W,) float32
        "owned_mask": np.stack(owned_list, axis=0),                                # (W, 44) bool
        "launched": np.stack(launched_list, axis=0),                               # (W, 44) float32
        "launch_frac": np.stack(frac_list, axis=0),                                # (W, 44) float32
    }
    if action_targets is not None:
        sample["target_slot"] = np.stack(target_list, axis=0)                      # (W, 44) int64
    return sample


def _pack_obs_window(game, fc, steps, player):
    """Pack observation-only arrays `(planets, pmask, pids, global)` for a `W`-turn window."""
    planets_list, pmask_list, pids_list, glob_list = [], [], [], []
    for t in steps:
        state = make_state(game, t)
        planets, pmask, pids = planet_tokens(game, fc, t, player, state=state)
        planets_list.append(planets)
        pmask_list.append(pmask)
        pids_list.append(pids)
        glob_list.append(global_token(game, fc, t, player))
    return (
        np.stack(planets_list, axis=0),                                            # (W, 44, 146)
        np.stack(pmask_list, axis=0),                                              # (W, 44)
        np.stack(pids_list, axis=0),                                               # (W, 44)
        np.stack(glob_list, axis=0),                                               # (W, 20)
    )


def collate_windows(samples):
    """Stack a list of window sample dicts along batch dim 0 -> dict of torch tensors."""
    return {key: torch.from_numpy(np.stack([s[key] for s in samples])) for key in samples[0]}


class TrajectoryDataset(IterableDataset):
    """Endless stream of consecutive `W`-turn windows from a per-worker RAM game pool."""

    def __init__(
        self,
        replay_root,
        split="train",
        window=4,
        td_horizons=None,
        pool_size=POOL_SIZE,
        samples_per_game=SAMPLES_PER_GAME,
        seed=0,
        include_targets=False,
        winners_only=False,
        allowed_agents=None,
        max_noise=None,
    ):
        self.root = Path(replay_root)
        self.entries = _eligible_entries(
            self.root,
            split,
            include_targets=include_targets,
            winners_only=winners_only,
            allowed_agents=allowed_agents,
            max_noise=max_noise,
        )
        if not self.entries:
            hint = "run `python precompute.py --targets --workers 8`" if include_targets else "run `python precompute.py`"
            raise ValueError(f"no eligible {split} games under {self.root} ({hint})")
        self.window = int(window)
        self.td_horizons = tuple(td_horizons) if td_horizons is not None else None
        self.pool_size = min(pool_size, len(self.entries))
        self.samples_per_game = samples_per_game
        self.seed = seed
        self.include_targets = include_targets

    def __iter__(self):
        worker = get_worker_info()
        worker_id, n_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = random.Random(f"traj-{self.seed}-{worker_id}")
        entries = self.entries[worker_id::n_workers] or self.entries

        def draw_entry():
            game_file, players = rng.choice(entries)
            game, fc, targets = _load_game_bundle(self.root, game_file, self.include_targets)
            return [game, fc, targets, players, rng.randint(1, self.samples_per_game)]

        pool = [draw_entry() for _ in range(self.pool_size)]
        while True:
            slot = pool[rng.randrange(len(pool))]
            game, fc, targets, players, _ = slot
            T = len(game)
            player = rng.choice(players)

            if self.td_horizons is not None:
                # Sample ending turn `t_end` before final turn so `dt > 0` whenever possible.
                lo = min(self.window - 1, max(T - 2, 0))
                hi = max(lo + 1, T - 1)
                t_end = rng.randrange(lo, hi)
                steps = _window_steps(t_end, self.window, T)
                sample = make_window_sample(game, fc, steps, player, action_targets=targets)

                h = rng.choice(self.td_horizons)
                t_next = min(t_end + h, T - 1)
                next_steps = _window_steps(t_next, self.window, T)
                np_p, np_m, np_id, np_g = _pack_obs_window(game, fc, next_steps, player)
                sample["next_planets"] = np_p                                      # (W, 44, 146)
                sample["next_pmask"] = np_m                                        # (W, 44)
                sample["next_pids"] = np_id                                        # (W, 44)
                sample["next_global"] = np_g                                       # (W, 20)
                sample["dt"] = np.float32(t_next - t_end)                          # ()
                sample["done"] = np.float32(t_end + h >= T - 1)                    # ()
            else:
                if T >= self.window:
                    t0 = rng.randrange(T - self.window + 1)
                    steps = list(range(t0, t0 + self.window))
                else:
                    steps = _window_steps(T - 1, self.window, T)
                sample = make_window_sample(game, fc, steps, player, action_targets=targets)

            yield sample
            slot[4] -= 1
            if slot[4] == 0:
                slot[:] = draw_entry()
                slot[4] = self.samples_per_game
