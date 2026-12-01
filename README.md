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

**Simulation & Data Plumbing (`functions/`):**
- `functions/sim.py` — Exact NumPy/Numba Orbit Wars physics engine
- `functions/forecast.py` — 50-turn no-launch fleet arrival buckets
- `functions/features.py` — Canonical 44-slot `[44, 146]` + `[20]` token builder (replay + live)
- `functions/replay.py`, `functions/dataset.py`, `functions/precompute.py`, `functions/generate_replays.py` — Replay data pipeline
- `functions/targeting.py` — **Cerebellum**: exact discrete-tick orbital intercept solver
- `functions/fastsim.py`, `functions/scripted.py`, `functions/eval_bots.py` — Fast sparring & benchmarking against 12 scripted bots

See [GEMINI.md](GEMINI.md) for the design philosophy and [DATASET_CARD.md](DATASET_CARD.md) for the replay feature schema.
