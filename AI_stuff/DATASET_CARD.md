# Dataset card: `ForecastDataset`

`dataset.ForecastDataset` is an endless, shuffled stream of training samples. Each
sample is **one player's view of one state of one recorded game**, turned into
fixed-size arrays: 44 planet tokens, one global token, and the targets. Fleets are
not inputs. What the fleets in flight will do (which planet they hit, when, and
what that does to the owner and garrison) is already in each planet token's
forecast blocks.

```python
from torch.utils.data import DataLoader
from dataset import ForecastDataset, collate

loader = DataLoader(ForecastDataset("replay_memory", "train"), batch_size=256,
                    collate_fn=collate, num_workers=8)
batch = next(iter(loader))   # dict of tensors, see "A batch" below
```

## Source data

| | |
|---|---|
| Games | 15,000 recorded games in `replay_memory/games/NNN/gNNNNNNN.npz` (index: `replay_memory/index.jsonl`) |
| Forecasts | one file per game in `replay_memory/forecast/NNN/gNNNNNNN.npz`, made by `precompute.py` |
| Players | 2 or 4 per game (scripted agents, some with action noise) |
| Starts | `standard` (symmetric opening) or `scrambled` (planets handed out at random) |
| Game length | about 230 states on average (233 in train, 228 in validation). A game has one more state than the number of turns played. |

**Splits.** By game index: `index % 10 == 0` is validation, everything else is
training. A game is only used if its forecast file exists.

| Split | Games | 2-player | 4-player | standard / scrambled | States |
|---|---|---|---|---|---|
| `train` | 13,500 | 5,370 | 8,130 | 10,773 / 2,727 | 3,152,020 |
| `validation` | 1,500 | 614 | 886 | 1,199 / 301 | 341,356 |

## How samples are drawn

- Each DataLoader worker reads games from its own share of the split's file list.
- Each worker keeps a pool of `POOL_SIZE = 64` games in memory, about 1.2 MB each.
- For every sample, the worker:
  1. picks a game from the pool uniformly;
  2. picks a state `t` uniformly from all of that game's states, including state 0 and the final state;
  3. picks a player uniformly from that game's players;
  4. builds the sample (`make_sample`).
- A game is swapped for a newly read random game after it has given `SAMPLES_PER_GAME = 128` samples. The first pool's counts are staggered so the swaps are spread out.

Some consequences:

- **Weighting.** A 4-player game contributes the same number of samples as a 2-player game, so each player of a 4-player game is seen half as often. Long games give the same number of samples as short ones.
- **Batches.** A batch comes from a single worker, so its 256 samples are drawn from that worker's ~64 games.
- **No epochs.** The stream never ends and has no `__len__`. The `seed` argument (combined with the worker id) makes it reproducible.
- **Memory.** About `POOL_SIZE × 1.2 MB` per worker, so roughly 0.6 GB with 8 workers.

## Point of view

Every sample is seen from one player's side:

- **Rotation.** The board is turned by whole quarter turns around the centre (50, 50) so that this player's starting planet is in the top-right quarter (x > 50, y > 50). All positions, velocities and the grids are rotated this way.
- **Owner classes.** Raw player ids never appear. Owners become classes:

  | Class | Name | Meaning |
  |---|---|---|
  | 0 | `neutral` | nobody owns it |
  | 1 | `me` | the player this sample is for |
  | 2 | `enemy+1` | enemy whose start is one quarter turn ahead of mine (anticlockwise, the way planets orbit) |
  | 3 | `enemy+2` | enemy whose start is opposite mine. **In a 2-player game the enemy is always this class.** |
  | 4 | `enemy+3` | enemy whose start is one quarter turn behind mine |

  Wherever a block is "per player class", the order is `me, enemy+1, enemy+2, enemy+3` (classes 1 to 4). Neutral is left out.

## One sample

A sample is a `dict` of numpy arrays. Keys come in this order:

| # | Key | Shape | dtype | Description |
|---|---|---|---|---|
| 1 | `grid_future` | `[4, 4, 4]` | float32 | Target: coarse ship distribution `GRID_AHEAD = 10` turns later (clamped to the final state). See "Ship grids". |
| 2 | `grid_now` | `[4, 4, 4]` | float32 | The same grid at state `t`, used for the "nothing changes" baseline. |
| 3 | `planets` | `[44, 146]` | float32 | Planet tokens, one row per slot. See "Planet token". |
| 4 | `pmask` | `[44]` | bool | `True` for a slot holding a real planet, `False` for padding. |
| 5 | `global` | `[20]` | float32 | Global token. See "Global token". |
| 6 | `win` | `[]` | float32 | 1.0 if this player's reward was 1, else 0.0. (In 110 games every player has reward 1, so all of them count as winners.) Mean ≈ 0.37. |
| 7 | `future_share` | `[]` | float32 | This player's ships ÷ all players' ships, `SHARE_AHEAD = 50` turns later (clamped to the final state). Ships means on planets plus in fleets, which is the game's score. In [0, 1], mean ≈ 0.37. |

## A batch

`collate` stacks the samples along a new first axis, keeping the keys and dtypes:

| Key | Shape | torch dtype |
|---|---|---|
| `grid_future`, `grid_now` | `[B, 4, 4, 4]` | float32 |
| `planets` | `[B, 44, 146]` | float32 |
| `pmask` | `[B, 44]` | bool |
| `global` | `[B, 20]` | float32 |
| `win`, `future_share` | `[B]` | float32 |

Every sample has the same shape, so there is no ragged data and no fleet mask.

## Planet slots

- There are `N_SLOTS = 44` slots: up to 40 planets plus up to 4 comets. Real samples have 20 to 44 planets, 29 on average.
- Planets fill the first `pmask.sum()` slots in order of **planet id**. The rest are padding.
- Padding rows are all zeros, and the encoder must ignore them via `pmask`.
- Comets are planets too (`is_comet = 1`). They only have a slot while they are on the board.
- A slot number means nothing across games: planet 7 in one game has nothing to do with planet 7 in another. Treat the slots as a set.

## Planet token: 146 features

Ship counts always enter as `log1p(ships) / 8`, so 1 ship ≈ 0.09, 100 ≈ 0.58 and 3,000 ≈ 1.0.

The forecast blocks come from running the fleets in flight forward with the exact game rules, for 50 turns, **assuming nobody launches anything new**. The 50 turns are grouped into 13 buckets of "turns ahead":

| Bucket `b` | 0 to 9 | 10 | 11 | 12 |
|---|---|---|---|---|
| Turns ahead | 1, 2, …, 10 (one turn each) | 11 to 15 | 16 to 25 | 26 to 50 |

### Columns 0 to 15: current state (`current_features`)

| Col | Name | Formula | Range seen | Notes |
|---|---|---|---|---|
| 0 | `x` | (x − 50) / 50 | −1 to 1 | rotated |
| 1 | `y` | (y − 50) / 50 | −1 to 1 | rotated |
| 2 | `vx` | Δx over the next turn / 4 | about −1 to 1 | rotated. 0 for a planet that doesn't move. Comets move 4 units per turn, the fastest of anything. |
| 3 | `vy` | Δy over the next turn / 4 | about −1 to 1 | rotated |
| 4 | `orbit_r` | distance from the centre / 50 | 0.2 to 1.3 | |
| 5 | `is_orbiting` | 0/1 | | 1 if it orbits the sun: starting orbit radius + planet radius < 50, and not a comet |
| 6 | `is_comet` | 0/1 | | |
| 7 | `radius` | radius / 3 | 0.33 to 0.87 | |
| 8 | `production` | ships per turn / 5 | 0.2 to 1 | |
| 9 | `ships` | log1p(garrison) / 8 | 0 to ~1.2 | |
| 10 | `comet_turns_left` | turns left on the board / 40 | 0 to 0.9 | 0 for non-comets |
| 11 to 15 | `owner` | one-hot owner class | | 11 neutral, 12 me, 13 enemy+1, 14 enemy+2, 15 enemy+3 |

### Columns 16 to 67: incoming ships, 13 buckets × 4 player classes

`col = 16 + 4*b + c`, where `b` is the bucket and `c` is 0 me, 1 enemy+1, 2 enemy+2, 3 enemy+3.

The value is `log1p(ships of that class that land on this planet during bucket b) / 8`. The block is sparse: about 1% of values are non-zero.

### Columns 68 to 132: projected owner, 13 buckets × 5 classes

`col = 68 + 5*b + k`, where `k` is the owner class (0 neutral to 4 enemy+3).

Each bucket is a one-hot of the owner at the end of that bucket's last turn, after the combat the forecast predicts. Exactly one 1 per bucket.

### Columns 133 to 145: projected garrison, 13 buckets

`col = 133 + b`, value `log1p(garrison at the end of bucket b) / 8`. This includes production.

A comet that leaves the board during the forecast keeps its last owner and garrison in these blocks.

## Global token: 20 features

| Col | Name | Formula | Range seen |
|---|---|---|---|
| 0 | `step` | t / 500 | 0 to 1 |
| 1 | `angular_velocity` | the game's orbit speed / 0.05 | 0.5 to 1 |
| 2 | `four_player` | 1 in a 4-player game | 0/1 |
| 3 to 6 | `ships` | log1p(ships on planets + in fleets) / 8 per class (me, en+1, en+2, en+3) | 0 to ~1.3 |
| 7 to 10 | `production` | total ships per turn of owned planets / 50 per class | 0 to ~2.2 |
| 11 | `next_comets` | min(turns until the next comet group, 100) / 100. 1 if no more comets. Groups appear at states 50, 150, 250, 350, 450. | 0 to 1 |
| 12 to 15 | `forecast_lost` | log1p(forecast ships lost) / 8 per class. Lost means flown into the sun, off the edge, or into a comet on the turn it leaves the board. | 0 to ~1 |
| 16 to 19 | `forecast_unresolved` | log1p(ships still flying after the 50-turn horizon) / 8 per class | 0 to ~0.5 |

Classes that don't exist in the game, such as enemy+1 and enemy+3 in a 2-player game, are always 0.

## Ship grids: `grid_now`, `grid_future`

`grid[c, row, col]` is the **share of all ships on the board** that belong to player class `c` and sit in that cell:

- `c`: 0 me, 1 enemy+1, 2 enemy+2, 3 enemy+3. Neutral planets are left out.
- The board is rotated like the planet tokens and cut into `GRID_N × GRID_N = 4 × 4` cells of 25 × 25 units.
- `row 0` is the bottom strip (small y) and `col 0` is the left strip (small x). So "me" at a standard start is in `row 2 to 3, col 2 to 3`.
- Planet garrisons count at the planet's centre; fleets count at their current position.
- The whole grid sums to 1 over all 64 values. It is all zeros only if nobody has any ships.
- It's sparse: about 70% of cells are 0.
- `GridModel` outputs 64 logits in `flatten` order: `index = 16*c + 4*row + col`.
- At the final state, `grid_future` equals `grid_now`, because the lookahead is clamped.

## Constants

To change these, edit the constants at the top of the file:

| Constant | Value | File | Meaning |
|---|---|---|---|
| `POOL_SIZE` | 64 | dataset.py | games kept in memory per worker |
| `SAMPLES_PER_GAME` | 128 | dataset.py | samples per game before it is swapped out |
| `VALIDATION_EVERY` | 10 | dataset.py | `index % 10 == 0` → validation |
| `SHARE_AHEAD` | 50 | dataset.py | lookahead for `future_share` |
| `GRID_N` | 4 | dataset.py | grid resolution (the grid shape is `[4, GRID_N, GRID_N]`) |
| `GRID_AHEAD` | 10 | dataset.py | lookahead for `grid_future` |
| `N_SLOTS` | 44 | features.py | planet slots |
| `PLANET_FEATS` / `GLOBAL_FEATS` | 146 / 20 | features.py | token widths |
| `SHIP_SCALE` | 8 | features.py | ships → `log1p(ships) / 8` |
| `HORIZON`, `BUCKETS` | 50, 13 buckets | forecast.py | forecast length and buckets (changing them means re-running `precompute.py`) |

## Caveats

- **The forecast ignores future launches.** It describes what the fleets already in flight will do, not what players will do next.
- **Comets that haven't spawned yet aren't forecast.** A fleet that will hit a comet appearing after state `t` is forecast as missing it. This affects about 0.7% of fleet outcomes (Test 2 in FORECAST.md).
- **Clamping at the end of a game.** States near the end have `future_share` and `grid_future` taken from the final state, so the real lookahead is shorter.
- **Ties.** `win` is 1 for every player in the 110 games where all rewards are 1.
- **The forecast uses less memory once loaded.** Inside the pool, the forecast's int32 arrays are stored as int16 when every value fits (always so far; the largest seen is 11,392). The features don't change: they were checked bit for bit.
