# Dataset Card: `ForecastDataset`

`functions.dataset.ForecastDataset` streams shuffled training samples from `replay_memory/`.
Each sample is **one player's canonical view of one state**, packed into fixed-size
arrays: 44 planet tokens, 1 global token, outcome targets, and per-planet launch
targets for auxiliary behavior cloning.

```python
from torch.utils.data import DataLoader
from functions.dataset import ForecastDataset, collate

loader = DataLoader(ForecastDataset("replay_memory", "train"), batch_size=256,
                    collate_fn=collate, num_workers=4)
batch = next(iter(loader))
```

## Source Data

| | |
|---|---|
| Games | 15,000 recorded games in `replay_memory/games/NNN/gNNNNNNN.npz` (`replay_memory/index.jsonl`) |
| Forecasts | One file per game in `replay_memory/forecast/NNN/gNNNNNNN.npz` (made by `precompute.py`) |
| Players | 2 or 4 per game (14 scripted/built-in agents, ~59% of games include action noise) |
| Starts | ~80% `standard` symmetric openings, ~20% `scrambled` mid-game positions |
| Split | `index % 10 == 0` -> `validation` (1,500 games), rest -> `train` (13,500 games) |

## Canonical Point of View

- **Rotation:** Board coordinates and velocities are rotated in quarter-turns around `(50, 50)` so the player's starting planet sits in the top-right quadrant (`x > 50, y > 50`).
- **Owner classes:** Raw player IDs never appear:
  - `0`: `neutral`
  - `1`: `me`
  - `2`: `enemy+1` (one quarter-turn anticlockwise from me)
  - `3`: `enemy+2` (opposite me — always the enemy in 2-player games)
  - `4`: `enemy+3` (one quarter-turn clockwise from me)

## Batch Tensor Shapes (`dataset.collate`)

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `planets` | `(B, 44, 146)` | float32 | Planet tokens sorted by planet ID, zero-padded |
| `pmask` | `(B, 44)` | bool | `True` for real planets, `False` for padding |
| `global` | `(B, 20)` | float32 | Whole-game summary |
| `win` | `(B,)` | float32 | `1.0` if this player won (`reward == 1`), else `0.0` |
| `future_share` | `(B,)` | float32 | Player's share of all ships 50 turns later (clamped to end of game) |
| `owned_mask` | `(B, 44)` | bool | Real planets owned by `player` with `ships > 0` (all `False` on final state) |
| `launched` | `(B, 44)` | float32 | `1.0` if this planet launched a valid fleet on turn `t` |
| `launch_frac` | `(B, 44)` | float32 | Fraction of garrison launched from this planet on turn `t` (`[0, 1]`) |

## Planet Token Layout (146 Features)

Ship counts enter as `log1p(ships) / 8`. The 50-turn no-launch forecast is grouped
into 13 buckets: single turns `1..10`, plus `11-15`, `16-25`, and `26-50`.

- **Cols `0..15` (Current state):**
  - `0..1`: rotated `(x - 50) / 50`, `(y - 50) / 50`
  - `2..3`: rotated next-turn velocity `vx / 4`, `vy / 4`
  - `4`: `orbit_r / 50`
  - `5..6`: `is_orbiting`, `is_comet` (0/1)
  - `7`: `radius / 3`
  - `8`: `production / 5`
  - `9`: `log1p(garrison) / 8`
  - `10`: `comet_turns_left / 40` (0 for non-comets)
  - `11..15`: owner one-hot (5 classes)
- **Cols `16..67` (Incoming ships):** `13 buckets x 4 player classes`, `log1p(ships) / 8`
- **Cols `68..132` (Projected owner):** `13 buckets x 5 classes`, one-hot owner at bucket end
- **Cols `133..145` (Projected garrison):** `13 buckets`, `log1p(garrison) / 8` at bucket end

## Global Token Layout (20 Features)

- `0`: `step / 500`
- `1`: `angular_velocity / 0.05`
- `2`: `1.0` in a 4-player game, else `0.0`
- `3..6`: `log1p(total ships) / 8` per player class
- `7..10`: `total production / 50` per player class
- `11`: `min(turns until next comet group, 100) / 100` (spawns at steps `50, 150, 250, 350, 450`)
- `12..15`: `log1p(forecast ships lost) / 8` per player class
- `16..19`: `log1p(forecast ships unresolved after 50 turns) / 8` per player class
