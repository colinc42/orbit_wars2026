# Command Reference

Quick cheat sheet for benchmarking, Elo estimation, generating custom/self-play replays, importing public Kaggle games, and retraining the brain modules.

> **Shell note:** Examples below use `python`. On Windows PowerShell with this repo's virtual environment, use `.venv\Scripts\python` (or activate it once with `.venv\Scripts\Activate.ps1`). On Linux/macOS, use `.venv/bin/python` (or `source .venv/bin/activate`).

---

## 1. Benchmark Models & Estimate Kaggle Elo

`functions/eval_bots.py` evaluates our trained agent, estimates its Kaggle Elo (± SE and 95% CI) against the calibrated ladder in `functions/competitors/elo_anchors.json`, and **automatically saves every benchmark game** (plus forecasts & action targets) into `replay_memory/`.

```bash
# Full latent-space planner (K=16 candidates) vs. the calibrated Kaggle competitor ladder:
python functions/eval_bots.py --mode planner --pool competitors --games 6 --candidates 16

# Compare against reactive policy only (no world-model lookahead) without saving replays:
python functions/eval_bots.py --mode reactive --pool competitors --games 6 --no-save-replays

# Compare 1-step lookahead vs. multi-horizon planner:
python functions/eval_bots.py --mode 1step --pool competitors --games 6 --candidates 16 --no-save-replays

# Benchmark against the 10 scripted bots only, or a specific list of opponents:
python functions/eval_bots.py --mode planner --pool scripted --games 10 --candidates 16
python functions/eval_bots.py --mode planner --opponents subham_v14,subham_v16,subham_v18,neekhil_v2 --games 6 --games-4p 0

# Recalibrate the competitor Elo ladder (runs parallel bot-vs-bot round-robin & updates elo_anchors.json):
python functions/eval_bots.py --calibrate-elo --games 6 --workers 8
```

**Key flags (`eval_bots.py`):**
- `--mode`: `planner` (multi-horizon dreaming, default), `1step` (1-step dreaming), or `reactive` (policy only).
- `--pool`: `competitors` (default calibrated 9-bot ladder), `scripted` (10 built-in bots), or `all`.
- `--opponents`: comma-separated list overriding `--pool` (e.g. `subham_v14,subham_v16`).
- `--games`: 2-player games per opponent (default `10`; `6` is a good balance since `subham_v18` and `neekhil_v2` are slower).
- `--games-4p`: 4-player free-for-all games (default `8`; pass `0` to skip).
- `--candidates`: number of candidate plans `K` proposed and evaluated per turn (default `16`).
- `--no-save-replays`: skip saving benchmark games to `replay_memory/`.
- `--device`: `cuda` or `cpu` (auto-detected by default).

### Adding More Kaggle Competitors
Drop any standalone Kaggle Orbit Wars `.py` submission (exposing `agent(obs, config)`) into `functions/competitors/`. It is auto-discovered by filename stem across `eval_bots.py`, `generate_custom_replays.py`, and `fastsim.py`. Run `--calibrate-elo` once afterward to include it in Elo estimation.

---

## 2. Generate Custom Replays (Self-Play & Sparring)

`functions/generate_custom_replays.py` generates a custom number of 2-player or 4-player games using any combination of our neural agents, downloaded Kaggle competitors, `.py` submissions, and scripted bots. Every game is saved atomically to `replay_memory/` with its `forecast/` and `action_targets/` precomputed.

```bash
# 50 games of 2-player self-play (planner vs. planner):
python functions/generate_custom_replays.py --games 50 --opponents planner,planner

# 60 games of planner sparring against strong Kaggle competitors:
python functions/generate_custom_replays.py --games 60 --opponents planner --pool subham_v14,subham_v16,subham_v18,neekhil_v2

# 40 four-player games drawn from a custom pool:
python functions/generate_custom_replays.py --games 40 --players 4 --pool planner,subham_v14,subham_v16,lead-sniper

# Fast parallel CPU bot-vs-bot games (no GPU neural agents -> uses multiple workers):
python functions/generate_custom_replays.py --games 100 --pool subham_v14,subham_v16,kvatsa5,lead-sniper --workers 6

# Add light exploration noise or scrambled mid-game starts:
python functions/generate_custom_replays.py --games 50 --opponents planner,planner --noise 0.05 --scrambled-prob 0.25 --seed 700000
```

**Available agent names:**
- **Our neural models:** `planner`, `1step`, `reactive`
- **Downloaded Kaggle competitors (`functions/competitors/`):** `neekhil_v2`, `subham_v18`, `subham_v16`, `subham_v14`, `kvatsa5` (or any path to a `.py` submission)
- **Scripted bots:** `starter`, `economist`, `comet-chaser`, `lead-sniper`, `snipe-all`, `greedy`, `trickler`, `opportunist`, `weakest-first`, `doomstack`, `gang-up`, `turtle`

**Key flags (`generate_custom_replays.py`):**
- `--games`: number of games to generate (default `20`).
- `--players`: `2` (default) or `4`.
- `--opponents`: comma-separated fixed seats; passing a single name without `--pool` (e.g. `--opponents planner`) automatically plays self-play.
- `--pool`: comma-separated pool used to fill remaining seats (rotates seats fairly every game).
- `--seed`: starting map seed (change this on repeat runs so you don't replay identical maps).
- `--max-gb`: hard disk cap for newly added `.npz` files (default `1.0`).
- `--source`: label saved in `index.jsonl["source"]` (defaults to `self_play` when all seats match, else `custom`).
- `--workers`: parallel CPU workers for pure bot-vs-bot runs (automatically forced to `1` whenever a neural GPU agent is playing).

---

## 3. Import Public High-Level Kaggle Replays

`functions/import_kaggle_replays.py` downloads real competition episodes from Hugging Face (`dnarso/orbit-wars`), converts and validates them bit-exact against `functions/sim.py`, skips any `episode_id` already in `replay_memory/index.jsonl`, deletes the temporary `.zip`, and precomputes `forecast/` + `action_targets/`.

```bash
# Import up to 1,500 games from a specific daily archive, strictly capped at 1.0 GB:
python functions/import_kaggle_replays.py --hf-file 6-16.zip --max-games 1500 --max-gb 1.0 --workers 6

# Import from an already-downloaded local zip of Kaggle episode JSONs:
python functions/import_kaggle_replays.py --local-zip path/to/episodes.zip --max-games 500 --max-gb 1.0
```

**Notes:**
- Available archives in `dnarso/orbit-wars`: `6-13.zip`, `6-14.zip`, `6-15.zip`, `6-16.zip`, `6-17.zip` (`6-17.zip` was already partially imported — 1,500 games, `0.22 GB`).
- Re-running on the same archive safely skips already-imported episode IDs.
- `--max-gb` bounds both the `.npz` games and their precomputed forecast/target sidecars (default `1.0`).

---

## 4. Retrain the Brain Modules on Expanded `replay_memory/`

All training scripts read from `replay_memory/` and save checkpoints to `checkpoints/`.

```bash
# Optional — only run if you want to refresh the Sensory Cortex (must retrain all 3 downstream modules afterward!):
python train_encoder.py --steps 15000 --batch-size 256 --workers 4

# Downstream cognition modules (all operate on the frozen checkpoints/encoder.pt):
python critic.py --steps 6000 --batch-size 256 --workers 4
python policy.py --steps 8000 --batch-size 256 --workers 4
python world_model.py --steps 3500 --batch-size 128 --workers 4
```

**Tips:**
- If you keep `checkpoints/encoder.pt` frozen, you can retrain `critic.py`, `policy.py`, and `world_model.py` independently (note: `world_model.py` uses `checkpoints/critic.pt` as a frozen auxiliary value loss, so train `critic.py` before `world_model.py`).
- On a different machine with fewer CPU cores or less RAM, lower `--workers` (e.g. `--workers 2` or `0`).
- After retraining, run `python functions/eval_bots.py --mode planner --pool competitors --games 6` to measure the new Estimated Kaggle Elo.
