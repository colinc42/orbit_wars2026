# orbit_wars2026

Brain-inspired latent-space PyTorch agent for the Kaggle [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars) competition.

## Project Layout

**AI Architecture (root — designed to be read and tinkered with directly):**
- `encoder.py` — **Sensory Cortex**: geometry-aware Transformer producing per-planet `z_local (B, 44, d)` and global `z_global (B, d)`
- `train_encoder.py` — Pretraining loop for the Sensory Cortex (`checkpoints/encoder.pt`)
- `world_model.py` — **Prefrontal Cortex**: action-conditioned multi-horizon LSTM dreaming in frozen latent space (`checkpoints/world_model.pt`)
- `critic.py` — **Limbic System**: latent-space valuation network $V(z)$ (`checkpoints/critic.pt`)
- `policy.py` — **Motor Cortex**: per-planet pointer action proposer generating $K$ candidate plans (`checkpoints/policy.pt`)
- `agent.py` — **Full Brain Planner**: latent-space lookahead wiring all 5 regions together

**Simulation, Data & Benchmarking Plumbing (`functions/`):**
- `functions/sim.py` — Exact NumPy/Numba Orbit Wars physics engine
- `functions/forecast.py` — 50-turn no-launch fleet arrival buckets
- `functions/features.py` — Canonical 44-slot `[44, 146]` + `[20]` token builder (replay + live)
- `functions/replay.py`, `functions/dataset.py`, `functions/precompute.py` — Replay storage, DataLoader, and forecast/action-target precomputation
- `functions/generate_replays.py` — Bulk scripted-bot replay generator
- `functions/generate_custom_replays.py` — Custom replay generator for any opponent lineup (including **self-play** and sparring vs. Kaggle competitors)
- `functions/import_kaggle_replays.py` — Importer for public high-level Kaggle Orbit Wars replay archives (`dnarso/orbit-wars`) with strict `--max-gb` cap
- `functions/targeting.py` — **Cerebellum**: exact discrete-tick orbital intercept solver
- `functions/competitors.py` + `functions/competitors/` — Auto-discovered open-source Kaggle competition agents (`kvatsa5`, `subham_v14`, `subham_v16`, `subham_v18`, `neekhil_v2`) + anchored Bradley-Terry Elo estimator
- `functions/fastsim.py`, `functions/scripted.py`, `functions/eval_bots.py` — Fast sparring, benchmarking (auto-saving replays), and Kaggle Elo estimation

## Common Workflows

### 1. Benchmark & Estimate Kaggle Elo (auto-saves games to `replay_memory/`)
```powershell
# Evaluate our latent lookahead planner against the calibrated Kaggle competitor ladder:
.venv\Scripts\python functions\eval_bots.py --mode planner --pool competitors --games 6 --candidates 16

# Evaluate reactive policy only (no world-model lookahead) or against scripted bots:
.venv\Scripts\python functions\eval_bots.py --mode reactive --pool competitors --games 6 --no-save-replays
.venv\Scripts\python functions\eval_bots.py --mode planner --pool scripted --games 10 --candidates 16

# Recalibrate the competitor Elo ladder (saves functions/competitors/elo_anchors.json):
.venv\Scripts\python functions\eval_bots.py --calibrate-elo --games 6 --workers 8
```
Drop any standalone Kaggle Orbit Wars `.py` submission (exposing `agent(obs, config)`) into `functions/competitors/` and it is automatically picked up by filename.

### 2. Generate Custom Replays (Self-Play or Custom Opponents)
```powershell
# 50 games of planner self-play (2-player):
.venv\Scripts\python functions\generate_custom_replays.py --games 50 --opponents planner,planner

# 60 games of planner sparring against strong Kaggle competitors:
.venv\Scripts\python functions\generate_custom_replays.py --games 60 --opponents planner --pool subham_v14,subham_v16,neekhil_v2

# 40 four-player games from a custom pool:
.venv\Scripts\python functions\generate_custom_replays.py --games 40 --players 4 --pool planner,subham_v14,subham_v16,lead-sniper

# Fast parallel CPU bot-vs-bot replays (no neural GPU agents):
.venv\Scripts\python functions\generate_custom_replays.py --games 100 --pool subham_v14,subham_v16,kvatsa5,lead-sniper --workers 6
```

### 3. Import More Public High-Level Kaggle Replays (capped by `--max-gb`)
```powershell
# Import from dnarso/orbit-wars (available archives: 6-13.zip .. 6-17.zip):
.venv\Scripts\python functions\import_kaggle_replays.py --hf-file 6-16.zip --max-games 1500 --max-gb 1.0 --workers 6
```

### 4. Retrain Brain Modules on Expanded `replay_memory/`
```powershell
.venv\Scripts\python train_encoder.py
.venv\Scripts\python critic.py
.venv\Scripts\python policy.py
.venv\Scripts\python world_model.py
```

See [COMMANDS.md](COMMANDS.md) for the full command & flag reference, [GEMINI.md](GEMINI.md) for the design philosophy, and [DATASET_CARD.md](DATASET_CARD.md) for the replay feature schema.
