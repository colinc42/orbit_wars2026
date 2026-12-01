"""PyTorch datasets streaming canonical player-POV states and transitions from replay_memory/.

`ForecastDataset`: single-state samples `(game, t, player)`:
  planets       (44, 146) float32   planet tokens (sorted by planet ID, zero-padded)
  pmask         (44,) bool          True for real planets, False for padding
  global        (20,) float32       global game summary
  win           () float32          1.0 if this player won, else 0.0
  future_share  () float32          player's share of all ships SHARE_AHEAD turns later
  owned_mask    (44,) bool          real planets owned by `player` with ships > 0
  launched      (44,) float32       1.0 if this planet launched a valid fleet at turn t
  launch_frac   (44,) float32       fraction of garrison launched at turn t
  target_slot   (44,) int64         [when include_targets=True] slot (0..43) hit by the launch, else -1

`SequenceDataset`: state-pair samples `(state_t, state_{t+dt})` for TD critic and world-model training.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from functions.features import N_SLOTS, global_token, planet_tokens
from functions.forecast import forecast_path, load_forecast
from functions.precompute import action_targets_path, load_action_targets
from functions.replay import Replay
from functions.sim import P_ID, P_OWNER, P_SHIPS, make_state

VALIDATION_EVERY = 10    # index % 10 == 0 -> validation
POOL_SIZE = 32           # games kept in memory per DataLoader worker (~40 MB/worker)
SAMPLES_PER_GAME = 128   # average samples drawn from a game before swapping it out
SHARE_AHEAD = 50         # turns ahead for the future_share outcome target


def _index_rows(replay_root, split):
    root = Path(replay_root)
    rows = [json.loads(line) for line in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if line]
    want_val = split == "validation"
    return [
        r for r in sorted(rows, key=lambda r: r["index"])
        if (r["index"] % VALIDATION_EVERY == 0) == want_val and forecast_path(root, r["file"]).exists()
    ]


def split_games(replay_root, split):
    """Return game file paths in `split` ('train' or 'validation') that have a forecast file."""
    return [r["file"] for r in _index_rows(replay_root, split)]


def _eligible_entries(replay_root, split, include_targets=False, winners_only=False, allowed_agents=None, max_noise=None):
    """Return list of `(game_file, eligible_player_ids)` matching the filter criteria."""
    root = Path(replay_root)
    allowed = set(allowed_agents) if allowed_agents is not None else None
    entries = []
    for row in _index_rows(root, split):
        if include_targets and not action_targets_path(root, row["file"]).exists():
            continue
        players = []
        for seat, (agent, eps, reward) in enumerate(zip(row["agents"], row["noise"], row["rewards"])):
            if winners_only and reward != 1:
                continue
            if allowed is not None and agent not in allowed:
                continue
            if max_noise is not None and eps > max_noise:
                continue
            players.append(seat)
        if players:
            entries.append((row["file"], tuple(players)))
    return entries


def _launch_targets(game, t, player, pids, raw_planets, target_planet=None):
    """Extract per-slot behavior-cloning labels for `player` at turn t."""
    owned_mask = np.zeros(N_SLOTS, dtype=bool)
    launched = np.zeros(N_SLOTS, dtype=np.float32)
    launch_frac = np.zeros(N_SLOTS, dtype=np.float32)
    target_slot = np.full(N_SLOTS, -1, dtype=np.int64)

    # Final state has no subsequent orders; leave owned_mask all-False so BC ignores it.
    if t >= len(game) - 1:
        return owned_mask, launched, launch_frac, target_slot

    garrison_of = {}
    slot_of = {int(pid): s for s, pid in enumerate(pids) if pid >= 0}
    for row in raw_planets:
        pid = int(row[P_ID])
        if int(row[P_OWNER]) == player and row[P_SHIPS] > 0:
            s = slot_of[pid]
            owned_mask[s] = True
            garrison_of[s] = float(row[P_SHIPS])

    a = game.arrays
    rows = game.action_rows(t)
    sent_by_slot = {}
    best_tgt_ships = {}
    tgt_slice = target_planet[rows] if target_planet is not None else None

    for idx, (who, pid, ships, valid) in enumerate(
        zip(
            a["action_player"][rows],
            a["action_planet"][rows],
            a["action_ships"][rows],
            a["action_valid"][rows],
        )
    ):
        if valid and who == player:
            s = slot_of.get(int(pid))
            if s is not None and owned_mask[s]:
                sent_by_slot[s] = sent_by_slot.get(s, 0.0) + float(ships)
                if tgt_slice is not None:
                    tgt_pid = int(tgt_slice[idx])
                    tgt_s = slot_of.get(tgt_pid, -1)
                    if tgt_s >= 0 and tgt_s != s and ships > best_tgt_ships.get(s, -1):
                        best_tgt_ships[s] = int(ships)
                        target_slot[s] = tgt_s

    for s, sent in sent_by_slot.items():
        launched[s] = 1.0
        launch_frac[s] = min(1.0, sent / garrison_of[s])

    return owned_mask, launched, launch_frac, target_slot


def make_sample(game, fc, t, player, action_targets=None):
    """Build one fixed-size training sample dict for `(game, t, player)`."""
    state = make_state(game, t)
    planets, pmask, pids = planet_tokens(game, fc, t, player, state=state)
    score = game.arrays["score"][min(t + SHARE_AHEAD, len(game) - 1)]
    tgt_arr = action_targets["target_planet"] if action_targets is not None else None
    owned_mask, launched, launch_frac, target_slot = _launch_targets(game, t, player, pids, state["planets"], tgt_arr)

    sample = {
        "planets": planets,                                                # (44, 146) float32
        "pmask": pmask,                                                    # (44,) bool
        "global": global_token(game, fc, t, player),                       # (20,) float32
        "win": np.float32(game.meta["rewards"][player] == 1),              # () float32
        "future_share": np.float32(score[player] / max(score.sum(), 1)),   # () float32
        "owned_mask": owned_mask,                                          # (44,) bool
        "launched": launched,                                              # (44,) float32
        "launch_frac": launch_frac,                                        # (44,) float32
    }
    if action_targets is not None:
        sample["target_slot"] = target_slot                                # (44,) int64
    return sample


def collate(samples):
    """Stack a list of sample dicts along batch dim 0 -> dict of torch tensors."""
    return {key: torch.from_numpy(np.stack([s[key] for s in samples])) for key in samples[0]}


def _load_game_bundle(root, game_file, include_targets=False):
    game = Replay(root / game_file)
    fc = load_forecast(forecast_path(root, game_file))
    for key, values in fc.items():
        if values.dtype == np.int32 and np.abs(values).max(initial=0) <= np.iinfo(np.int16).max:
            fc[key] = values.astype(np.int16)
    targets = load_action_targets(action_targets_path(root, game_file)) if include_targets else None
    return game, fc, targets


class ForecastDataset(IterableDataset):
    """Endless stream of shuffled `(game, t, player)` samples from a per-worker RAM pool."""

    def __init__(
        self,
        replay_root,
        split="train",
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
            raise ValueError(f"no eligible {split} games under {self.root} (run precompute.py)")
        self.pool_size = min(pool_size, len(self.entries))
        self.samples_per_game = samples_per_game
        self.seed = seed
        self.include_targets = include_targets

    def __iter__(self):
        worker = get_worker_info()
        worker_id, n_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = random.Random(f"{self.seed}-{worker_id}")
        entries = self.entries[worker_id::n_workers] or self.entries

        def draw_entry():
            game_file, players = rng.choice(entries)
            game, fc, targets = _load_game_bundle(self.root, game_file, self.include_targets)
            return [game, fc, targets, players, rng.randint(1, self.samples_per_game)]

        pool = [draw_entry() for _ in range(self.pool_size)]
        while True:
            slot = pool[rng.randrange(len(pool))]
            game, fc, targets, players, _ = slot
            t = rng.randrange(len(game))
            player = rng.choice(players)
            yield make_sample(game, fc, t, player, action_targets=targets)
            slot[4] -= 1
            if slot[4] == 0:
                slot[:] = draw_entry()
                slot[4] = self.samples_per_game


class SequenceDataset(IterableDataset):
    """Endless stream of `(state_t, state_{t+dt})` pairs for TD critic & world-model training."""

    def __init__(
        self,
        replay_root,
        split="train",
        horizons=(10,),
        pool_size=POOL_SIZE,
        samples_per_game=SAMPLES_PER_GAME,
        seed=0,
        include_targets=False,
    ):
        self.root = Path(replay_root)
        self.entries = _eligible_entries(self.root, split, include_targets=include_targets)
        if not self.entries:
            raise ValueError(f"no eligible {split} games under {self.root} (run precompute.py)")
        self.horizons = tuple(horizons)
        self.pool_size = min(pool_size, len(self.entries))
        self.samples_per_game = samples_per_game
        self.seed = seed
        self.include_targets = include_targets

    def __iter__(self):
        worker = get_worker_info()
        worker_id, n_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = random.Random(f"seq-{self.seed}-{worker_id}")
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
            t = rng.randrange(max(T - 1, 1))
            player = rng.choice(players)
            h = rng.choice(self.horizons)
            t_next = min(t + h, T - 1)

            sample = make_sample(game, fc, t, player, action_targets=targets)
            next_planets, next_pmask, _ = planet_tokens(game, fc, t_next, player)
            sample["next_planets"] = next_planets                          # (44, 146) float32
            sample["next_pmask"] = next_pmask                              # (44,) bool
            sample["next_global"] = global_token(game, fc, t_next, player) # (20,) float32
            sample["dt"] = np.float32(t_next - t)                          # () float32
            sample["done"] = np.float32(t + h >= T - 1)                    # () float32
            yield sample

            slot[4] -= 1
            if slot[4] == 0:
                slot[:] = draw_entry()
                slot[4] = self.samples_per_game


DEFAULT_HORIZONS = (1, 2, 3, 5, 10, 25)


class MultiHorizonDataset(IterableDataset):
    """Stream `(state_t, action_t, states_{t + h for h in horizons})` for world-model training.

    Trains on ALL games (winning, losing, clean, and noisy) so the world model
    learns the real consequences of both good moves and blunders.
    """

    def __init__(
        self,
        replay_root,
        split="train",
        horizons=DEFAULT_HORIZONS,
        pool_size=24,
        samples_per_game=128,
        seed=0,
    ):
        self.root = Path(replay_root)
        self.entries = _eligible_entries(self.root, split, include_targets=True)
        if not self.entries:
            raise ValueError(f"no eligible {split} games with forecasts & action targets under {self.root}")
        self.horizons = tuple(horizons)
        self.pool_size = min(pool_size, len(self.entries))
        self.samples_per_game = samples_per_game
        self.seed = seed

    def __iter__(self):
        worker = get_worker_info()
        worker_id, n_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = random.Random(f"mh-{self.seed}-{worker_id}")
        entries = self.entries[worker_id::n_workers] or self.entries

        def draw_entry():
            game_file, players = rng.choice(entries)
            game, fc, targets = _load_game_bundle(self.root, game_file, include_targets=True)
            return [game, fc, targets, players, rng.randint(1, self.samples_per_game)]

        pool = [draw_entry() for _ in range(self.pool_size)]
        H = len(self.horizons)
        while True:
            slot = pool[rng.randrange(len(pool))]
            game, fc, targets, players, _ = slot
            T = len(game)
            if T < 2:
                slot[:] = draw_entry()
                continue
            t = rng.randrange(T - 1)
            player = rng.choice(players)

            sample = make_sample(game, fc, t, player, action_targets=targets)
            fut_p, fut_m, fut_g, fut_valid = [], [], [], []
            for h in self.horizons:
                t_k = min(t + h, T - 1)
                p_k, m_k, _ = planet_tokens(game, fc, t_k, player)
                fut_p.append(p_k)
                fut_m.append(m_k)
                fut_g.append(global_token(game, fc, t_k, player))
                fut_valid.append(t + h < T)

            sample["fut_planets"] = np.stack(fut_p, axis=0)                # (H, 44, 146) float32
            sample["fut_pmask"] = np.stack(fut_m, axis=0)                  # (H, 44) bool
            sample["fut_global"] = np.stack(fut_g, axis=0)                 # (H, 20) float32
            sample["fut_valid"] = np.array(fut_valid, dtype=bool)          # (H,) bool
            yield sample

            slot[4] -= 1
            if slot[4] == 0:
                slot[:] = draw_entry()
                slot[4] = self.samples_per_game
