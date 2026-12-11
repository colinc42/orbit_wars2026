# Command Reference

Quick cheat sheet for benchmarking (both the `planner_approach/` Transformer agent and the `graph_approach/` LGN-V1 spatial-graph agent), Kaggle Elo & leaderboard rank estimation, head-to-head neural-vs-neural matches, generating custom/self-play replays, importing public Kaggle games, and retraining the brain modules.

> **Shell note:** Examples below use `python`. On Windows PowerShell with this repo's virtual environment, use `.venv\Scripts\python` (or activate it once with `.venv\Scripts\Activate.ps1`). On Linux/macOS, use `.venv/bin/python` (or `source .venv/bin/activate`).

---

## 1. Benchmark Models & Estimate Kaggle Elo / Rank

`functions/eval_bots.py` evaluates our trained agents against a diverse calibrated ladder (spanning scripted baselines up to verified Kaggle Top-15 Gold Medal agents like `#8 Ender (1701)` and `#13 Luca (1640)`), estimates **Kaggle Leaderboard Score (± SE, 95% CI)** and **Estimated Final Kaggle Rank / Percentile / Medal Tier** (mapped against all 4,729 teams from the final Kaggle leaderboard), reports per-turn latency, seat balance, and 4-player FFA placement, and **automatically saves every benchmark game** (plus forecasts & action targets) into `replay_memory/` unless `--no-save-replays` is passed.

### Benchmarking the `graph_approach/` (LGN-V1 Spatial-Graph) Models

```bash
# Full LGN-V1 spatial-graph planner (K=16 candidates, H=3 horizon) vs. the full calibrated ladder:
python functions/eval_bots.py --mode graph_planner --pool competitors --games 6 --candidates 16 --horizon 3 --no-save-replays

# Fast high-signal benchmark against the top-tier competitors only (Gold/Silver/Bronze bots):
python functions/eval_bots.py --mode graph_planner --pool top --games 8 --candidates 16 --horizon 3 --no-save-replays --log-history

# Compare reactive vs. 1-step vs. multi-step LGN-V1 dreaming:
python functions/eval_bots.py --mode graph_reactive --pool top --games 6 --no-save-replays
python functions/eval_bots.py --mode graph_1step --pool top --games 6 --candidates 16 --no-save-replays

# Head-to-head: LGN-V1 graph_planner vs. Transformer planner!
python functions/eval_bots.py --mode graph_planner --opponents planner --games 12 --games-4p 0 --no-save-replays
```

### Benchmarking the `planner_approach/` (Transformer) Models

```bash
# Full latent-space planner (K=16 candidates) vs. the calibrated Kaggle competitor ladder:
python functions/eval_bots.py --mode planner --pool competitors --games 6 --candidates 16

# Fast top-tier benchmark (and append result to planner_approach/checkpoints/benchmark_history.jsonl):
python functions/eval_bots.py --mode planner --pool top --games 8 --candidates 16 --no-save-replays --log-history

# Compare reactive policy vs. 1-step lookahead:
python functions/eval_bots.py --mode reactive --pool top --games 6 --no-save-replays
python functions/eval_bots.py --mode 1step --pool top --games 6 --candidates 16 --no-save-replays

# Benchmark against all 10 scripted bots, or a specific list of opponents (bots or neural specs):
python functions/eval_bots.py --mode planner --pool scripted --games 10 --candidates 16
python functions/eval_bots.py --mode planner --opponents ender,luca,jacklvd_v2,mors_v45,subham_v18 --games 6 --games-4p 0
```

### Recalibrating the Multi-Anchor Kaggle Elo Ladder

```bash
# Run parallel bot-vs-bot calibration tournament & update functions/competitors/elo_anchors.json:
python functions/eval_bots.py --calibrate-elo --games 6 --workers 6 --no-save-replays

# Incremental calibration (reuses existing elo_anchors.json tallies; only plays newly added bots!):
python functions/eval_bots.py --calibrate-elo --merge --games 6 --workers 6 --no-save-replays

# Optional: full all-pairs round-robin (slower for 20 bots, tightest possible standard errors):
python functions/eval_bots.py --calibrate-elo --full-rr --games 6 --workers 6 --no-save-replays
```

**Key flags (`eval_bots.py`):**
- `--mode`: `planner`, `1step`, `reactive` (`planner_approach/` architecture) or `graph_planner`, `graph_1step`, `graph_reactive` (`graph_approach/` LGN-V1 architecture).
- `--pool`: `competitors` (default calibrated 20-bot ladder), `top` (top 10 strongest calibrated bots for fast iteration), `scripted` (10 built-in bots), or `all`.
- `--opponents`: comma-separated list overriding `--pool` — accepts scripted bots, downloaded Kaggle competitors, `.py` files, **and neural specs** (`planner`, `graph_planner`, etc.) for head-to-head neural benchmarks!
- `--opponents-4p`: optional 3 comma-separated opponents for the 4P FFA lobby (defaults to `luca,mors_v45,subham_v16`).
- `--games`: 2-player games per opponent (default `8`; `6` is fast and balanced).
- `--games-4p`: 4-player free-for-all games (default `8`; pass `0` to skip).
- `--candidates`: number of candidate plans `K` proposed and evaluated per turn (default `16`).
- `--horizon`: imagined rollout depth `H` for `graph_planner` (default `3`).
- `--planner-ckpt-dir`: checkpoint folder for `planner`/`1step`/`reactive` modes (default `planner_approach/checkpoints`).
- `--graph-ckpt-dir`: checkpoint folder for `graph_*` modes (default `graph_approach/checkpoints`).
- `--rollout-policy`: for `graph_planner`, use greedy policy continuation during multi-step dreams.
- `--log-history`: append a JSON summary row to `planner_approach/checkpoints/benchmark_history.jsonl` (or `graph_approach/checkpoints/benchmark_history.jsonl`).
- `--no-save-replays`: skip saving benchmark games to `replay_memory/`.
- `--device`: `cuda` or `cpu` (auto-detected by default).

### Included Kaggle Competitors (`functions/competitors/`)
- **Top-15 Gold Medal Neural RL:** `hober_malloc` (#2, **1800.1** — SimJeg ModernBERT + 1D-CNN in JAX), `ender` (#8, **1701.0** — PyTorch PPO + tangent interval geometry), `cjboey` (#9, **1687.1** — 2P/4P JAX/Flax PPO ensemble), `luca` (#13, **1640.0** — Pure-NumPy Self-Play PPO OrbitNet, 2P & 4P).
- **Silver/Bronze Model-Based Flow Planners:** `mors_v45` (#203, **1152.3** Silver — SPSA-tuned flow planner), `jacklvd_v2` (~1106 flow planner).
- **Forward-Sim Heuristics:** `subham_v18`, `neekhil_v2`, `subham_v16`, `subham_v14`, `ykhnkf` (#167, **1172.5** Silver).
- **Diverse Independent Public & Local Bots:** `exact_tactician` (local exact `forecast()` + `TargetSolver` bot), `ow_proto` (>1000 public Kaggle baseline), `erdem_cmaes` (#1624, **832.6** — CMA-ES exact physics), `azxav_bc` (Transformer Behavior Cloning), `kvatsa5`.

> **Installing High-Elo Competitor Packs on a Fresh Clone:** The `.py` wrappers above are tracked in Git, while the 6 largest model/code packs (`hober_malloc`, `ender`, `cjboey`, `luca`, `mors_v45`, `jacklvd_v2`) live under `.gitignore`d `functions/competitors/_packs/`. Download all 6 automatically in one command (note: `hober_malloc` requires `jax`, and `cjboey` requires `jax` + `pip install --no-deps flax`):
> ```powershell
> .venv\Scripts\python functions\fetch_competitors.py
> ```

Drop any additional standalone Kaggle Orbit Wars `.py` submission (exposing `agent(obs)` or `agent(obs, config)`) into `functions/competitors/`. It is auto-discovered by filename stem across `eval_bots.py`, `generate_custom_replays.py`, and `fastsim.py`. Run `--calibrate-elo` once afterward to include it in Elo estimation.

---

## 2. Generate Custom Replays (Self-Play & Sparring)

`functions/generate_custom_replays.py` generates a custom number of 2-player or 4-player games using any combination of our neural agents (`planner`, `1step`, `reactive`, `graph_planner`, `graph_1step`, `graph_reactive`), downloaded Kaggle competitors, `.py` submissions, and scripted bots. Every game is saved atomically to `replay_memory/` with its `forecast/` and `action_targets/` precomputed.

```bash
# 50 games of 2-player self-play (graph_planner vs. graph_planner):
python functions/generate_custom_replays.py --games 50 --opponents graph_planner,graph_planner

# 60 games of graph_planner sparring against top Kaggle Gold/Silver competitors:
python functions/generate_custom_replays.py --games 60 --opponents graph_planner --pool ender,luca,jacklvd_v2,mors_v45,subham_v18

# 40 four-player games drawn from a strong diverse pool:
python functions/generate_custom_replays.py --games 40 --players 4 --pool graph_planner,luca,mors_v45,subham_v16

# Fast parallel CPU bot-vs-bot games (no GPU neural agents -> uses multiple workers):
python functions/generate_custom_replays.py --games 100 --pool ender,luca,jacklvd_v2,mors_v45,subham_v16 --workers 6

# Add light exploration noise or scrambled mid-game starts:
python functions/generate_custom_replays.py --games 50 --opponents planner,planner --noise 0.05 --scrambled-prob 0.25 --seed 700000
```

**Available agent names:**
- **Our neural models:** `planner`, `1step`, `reactive`, `graph_planner`, `graph_1step`, `graph_reactive`
- **Downloaded Kaggle competitors (`functions/competitors/`):** `hober_malloc`, `ender`, `cjboey`, `luca`, `mors_v45`, `jacklvd_v2`, `ykhnkf`, `subham_v18`, `neekhil_v2`, `subham_v16`, `subham_v14`, `exact_tactician`, `ow_proto`, `erdem_cmaes`, `azxav_bc`, `kvatsa5` (or any path to a `.py` submission)
- **Scripted bots:** `random`, `starter`, `nearest-sniper`, `lead-sniper`, `weakest-first`, `economist`, `trickler`, `doomstack`, `turtle`, `comet-chaser`, `hunter`, `gang-up`, `sweeper`

**Key flags (`generate_custom_replays.py`):**
- `--games`: number of games to generate (default `20`).
- `--players`: `2` (default) or `4`.
- `--opponents`: comma-separated fixed seats; passing a single name without `--pool` (e.g. `--opponents graph_planner`) automatically plays self-play.
- `--pool`: comma-separated pool used to fill remaining seats (rotates seats fairly every game).
- `--horizon` / `--graph-ckpt-dir`: rollout horizon & checkpoint directory for `graph_*` agents.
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

---

## 4. Retrain the Brain Modules on Expanded `replay_memory/`

### Planner Approach (`planner_approach/checkpoints/`)
```bash
# Optional — refresh Sensory Cortex (must retrain all 3 downstream modules afterward):
python planner_approach/train_encoder.py --steps 15000 --batch-size 256 --workers 4

# Downstream cognition modules (operate on frozen planner_approach/checkpoints/encoder.pt):
python critic.py --steps 6000 --batch-size 256 --workers 4
python policy.py --steps 8000 --batch-size 256 --workers 4
python planner_approach/world_model.py --steps 3500 --batch-size 128 --workers 4
```

### Graph Approach (`graph_approach/checkpoints/`)
```bash
# Pretrain LGN-V1 Spatial-Graph Sensory Encoder:
python graph_approach/train_graph_encoder.py --steps 12000 --window 4 --batch-size 64 --workers 4

# Downstream Critic, ActionProposer, and Action-Conditioned World Model:
python graph_approach/train_downstream.py --stage all
```
