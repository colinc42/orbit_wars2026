# Orbit Wars — Brain-Inspired Real-Time Learning (RTL) Agent

A PyTorch research project for the Kaggle [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars) orbital strategy environment exploring **continuous real-time learning in compressed latent space** (*Voyager One*).

Instead of freezing a static policy after offline training, the RTL agent compresses every 44-planet orbital board state into a single **`256`-dimensional working-memory vector (`z_dream`)**, dreams counterfactual futures autoregressively over power-of-two horizons `(1, 2, 4, 8, 16, 32)`, recalls and **reconsolidates** similar episodic memories during live matches, and consolidates experience through a **4-stage post-game sleep cycle** (NREM replay, REM concept-axis dreaming, prototype merging/reconsolidation, and slow neocortical weight anchoring).

---

## AI Collaboration Disclosure & Author's Reflection

In this project, I decided to use more AI assistance than I usually would. Orbit Wars was an ambitious choice for a project, and in order to make things come together quickly I decided to let the Gemini 4 Neon do essentially all of the actual coding. But I swear, this does not mean that I have no understanding of the contents of this project. I don't know everything about the contents of the files in any folders, I have very good knowledge of the contents of the files in the root folder. The ideas for the model architecture were my own, I have been very involved in the design and itteration process. I used AI heavily, but my hope is that the results justify that usage. Part of why I leaned on the AI is that I could not stop the feature creep, and so I just gave in to it. There is an entire complicated architecture behind the AI, and also a GUI to view games happening as the model learns. The model learns in real time from opponents as it plays against them by fetching batches of training data which have an encoding that is similar to the current states encoding. Parts of the architecture underwent pretraining, and one part of it, the rtl_encoder, has it's weights frozen after pretraining. All this is to say, doing this on my own without AI assitance would take a lot longer than a semester. I was honestly struggling a lot to code too, I had so many ideas and not enough time so I couldn't even decide where to begin.

> **[AUTHOR TODO — Replace this placeholder block with your own statement & reflection in your own voice before submitting.]
> **Suggested points to cover in your own words:**
> - **Scope vs. base requirement:** Why you expanded a small class assignment into a modular cognitive RTL architecture + interactive training GUI, and the prior discussions with your instructors about leaning heavily on AI coding assistance to make that scope feasible.
> - **Honest division of labor:**
>   - **What the AI assistant (Antigravity / Gemini) did:** Authored virtually all of the Python/PyTorch implementation, training loops, simulation/benchmarking infrastructure, unit tests, Tkinter GUI, and technical documentation drafts.
>   - **What you drove and learned (factual context from our design & debugging sessions for reference):**
>     - Conceived the overall brain-inspired modular boundary (frozen sensory cortex vs. plastic internal cognition) and pivoted the project to real-time online learning inside a single compressed 256-dim working-memory vector (`z_dream`).
>     - Questioned `D_MODEL = 128` sparsity and pushed for decoupled compact slots (`d_local = 32, d_global = 64`) + cross-attention prioritization into `256` dims.
>     - Proposed core cognitive mechanisms translated directly into code: **reconsolidation-on-recall** (*"remembering the last time we remembered"*), **self-referential action prediction** (`a_hat_1` carried into the next turn as an auxiliary proposer), **Dual Sequence Critics** (Power Balance + Dream Confidence evaluated over full trajectories), **4-stage sleep** with prototype merging and linear semantic directions (`ConceptAxes`, inspired by vector directions in representation space), **exact global top-K memory retrieval** so rare states aren't missed by random subsampling, and **smooth diminishing-returns confidence** (`ln(conf)` instead of a flat floor).
>     - Diagnosed critical failure modes visually and experimentally: caught the **`PowerCritic` positive-class collapse (`+1.00` bar while losing)** and **late-game ship-stack hoarding** while watching Game 1 live in the GUI (leading directly to the 50/50 balanced memory bank fix, RL time-discounted territory/production value shaping, and subcortical reflex proposals); spotted that frozen post-life evaluation unplugged test-time adaptation (motivating `--mode rtl_live`) and that Pre-Life needed an apples-to-apples re-benchmark after the Critic/Reflex upgrade.
> - **Personal reflection:** What surprised you most about building and watching a living neural agent (including honest takeaways about where the 22× compression bottleneck still trails the static offline `graph_planner` baseline).

---

## Cognitive Architecture Overview

```mermaid
flowchart LR
    Raw["Raw Board State<br/>44 Planets + 50t Forecast"] --> S1["Stage 1: SensoryEncoder<br/>(Frozen, 97k params)<br/>z_local (44x32), z_global (64)"]
    S1 --> Comp["Stage 2: MemoryCompressor<br/>(Plastic, 6 Cross-Attn Queries)<br/>z_dream = [z_global(64) | slots(192)]"]
    Comp --> Dec["DreamDecoder + 4 Linear ConceptAxes<br/>(phase, ship_adv, tempo, danger)"]
    Comp <--> Mem["EpisodicMemoryBank (GPU)<br/>Exact Top-8 + Stochastic-16 + Balanced-8<br/>Reconsolidation-on-Recall & Prototype Merge"]
    Comp --> Prop["Motor Cortex: RTLActionProposer<br/>HOLD + Carried a_hat_1 + Greedy + Reflex + Swarms"]
    Prop --> WM["Prefrontal Cortex: SelfRefWorldModel<br/>2-Layer LSTM over (1, 2, 4, 8, 16, 32)<br/>Predicts z_hat_k (256) & Own Action a_hat_k (64)"]
    WM -->|"Carry a_hat_1 (chosen + Plan B)"| Prop
    WM --> PC["PowerCritic (Seq Transformer)<br/>RL Discounted Win + 32t Territory/Prod"]
    WM --> CC["ConfidenceCritic (Seq Transformer)<br/>Dream-vs-Reality Grounding"]
    PC & CC --> Sel["Risk-Aware Selection<br/>U = Score + 0.10 * ln(conf)"]
    Sel --> Cer["Cerebellum: TargetSolver<br/>Exact Orbital Intercept Angles"]
```

For full mathematical details, hyperparameters, pretraining curves, and ablation tables, see **[RTL_ARCHITECTURE.md](RTL_ARCHITECTURE.md)**.

### Repository Layout

**Root — Real-Time Learning (RTL) Cognitive Stack (Primary Focus):**
- [`rtl_encoder.py`](rtl_encoder.py) & [`train_rtl_encoder.py`](train_rtl_encoder.py) — Stage-1 frozen `SensoryEncoder` (`97k` params, `d_local=32`, `d_global=64`), Stage-2 plastic `MemoryCompressor` (`M=6` queries → `z_dream (256)`), `DreamDecoder`, and 4 linear `ConceptAxes`.
- [`LSTM_World_Model.py`](LSTM_World_Model.py) — Permutation-equivariant `ActionEncoder` (`64`-dim) and self-referential 2-layer LSTM `SelfRefWorldModel` rolling out over Weber–Fechner power-of-two horizons `(1, 2, 4, 8, 16, 32)`.
- [`rtl_modules.py`](rtl_modules.py) — `RTLActionProposer` (fresh proposals + carried `a_hat_1` decoding), `PowerCritic` (RL discounted return + 32-turn production/planet shaping), `ConfidenceCritic`, and log-confidence risk-aware selection.
- [`train_rtl_bootstrap.py`](train_rtl_bootstrap.py) — 3-stage offline bootstrap pretraining (`checkpoints/rtl_bootstrap.pt`, `2.45M` plastic params).
- [`RTL_Agent.py`](RTL_Agent.py) — `RTLBrain`, live `RTLAgent` (with subcortical `propose_reflex_plans` evaluated in latent space), and GPU `EpisodicMemoryBank` (exact global cosine search, 50/50 win/loss balance, reconsolidation-on-recall, prototype merging, smart sleep sweep, synaptic pruning).
- [`realtime.py`](realtime.py) — Continuous life loop, two-speed elastic weights, 4-stage post-game sleep consolidation (NREM + REM + Reconsolidate/Merge/Prune + Neocortical EMA), and `LiveAdaptingRTLAgent` (`--mode rtl_live`).
- [`rtl_gui.py`](rtl_gui.py) — Game-like **RTL Neural Life Lab** Tkinter GUI: Main Menu (*Continue Voyager One* / *Birth New Agent*), 3 experience planners (*Random Pool Checkboxes*, *3-Choice Challenger Draft*, *Custom Queue*), live space arena with gold attention spotlights, Dual Critic & Concept Axis gauges, and Win-Rate Sparkline.

**Supporting Infrastructure & Earlier Offline Baselines:**
- [`functions/`](functions/) — Fast NumPy/Numba Orbit Wars physics (`sim.py`, `fastsim.py`), exact orbital intercept solver (`targeting.py`), 50-turn forecast feature packer (`forecast.py`, `features.py`), replay dataset/importers, calibrated Kaggle competitor ladder (`competitors.py`, `eval_bots.py`), and shared neural utilities (`nn_utils.py`).
- [`planner_approach/`](planner_approach/) & [`graph_approach/`](graph_approach/) *(brief comparison baselines)* — Earlier static offline latent-planner architectures (`planner` and `graph_planner`, the latter keeping full `44×128 = 5,632`-float recurrent state to reach `743` static Elo, serving as a reference benchmark against RTL's `22×` smaller `256`-dim plastic state).

---

## Headline Experimental Results

### 1. Voyager One's First 20-Game Life (`4,579` turns, `2,614` live + sleep updates)
During its first continuous live session (`economist`, `lead-sniper`, `subham_v14`, `subham_v16`, `ow_proto` — 4 games each):
- **In-Life Improvement:** Climbed from **`3/10 (30%)`** in Games 1–10 to **`5/10 (50%)`** in Games 11–20, defeating **every opponent in the pool** (including **`2/4` vs. 733-Elo `ow_proto`**) with **4 comebacks** from `≤ 35%` ship share (including rallying from `19.8%` vs. `lead-sniper`).
- **Un-Learning Passivity:** Three early/mid-life turtle freeze-ups (`1,128`–`2,406` ship stacks in G4, G9, G11) vanished completely in Games 12–20 (`maxStack ≤ 562`; all 8 wins were total board wipeouts averaging `83%` active turns).
- **Healthy Memory & Two-Speed Plasticity:** `EpisodicMemoryBank` grew from `12,000 → 16,557` anchors at an exact **`0.500`** win/loss balance (recurring strategic prototypes recalled up to `242` times), while slow-LR `compressor` drifted gently (`10.4%` L2) and fast cognitive modules adapted substantially (`world_model 29.7%`, `proposer 18.1%`, `power_critic 15.2%`).

### 2. Ablation & Benchmark Summary (7-Bot Calibrated Kaggle Ladder, 6 games/bot = 42 games)

| Agent / Mode | Description | 7-Bot Wins | Est. Kaggle Elo (± SE) | vs. `planner` \| `graph_planner` | Avg / Max Latency |
|---|---|---:|---:|---:|---:|
| `rtl_reactive` | Same `RTLActionProposer`, **no dreaming** (`greedy_plan`) | 4/42 (9.5%) | `399.1 ± 38.5` | — | 14.2 ms / 251 ms |
| **Pre-Life (`rtl_bootstrap.pt`, `K=20`)** | Exact birth weights of Voyager One (RL + Reflex, frozen) | **13/42 (31.0%)** | **`522.3 ± 27.8`** | 1/6 \| 0/6 | 51.3 ms / 682 ms |
| **Voyager One — Frozen (`--mode rtl`)** | Consolidated post-life weights (`rtl_agent.pt`), live updates OFF | 9/42 (21.4%) *(incl. `2/6` unseen `exact_tactician`)* | `476.5 ± 30.1` | 0/6 \| 0/6 | 48.3 ms / 628 ms |
| **Voyager One — Live (`rtl_live`, reset/game)** | Post-life weights + **active test-time memory adaptation** (reset each match) | **12/42 (28.6%)** *(incl. `1/6` vs 820-Elo `erdem_cmaes`!)* | **`511.5 ± 28.2`** *(+35 Elo vs frozen)* | **0/6 \| 2/6 (33.3%!)** | 226.5 ms / 823 ms |
| **Voyager One — Persistent Blocked (`rtl_live`)** | Continuous context-switching across 42 straight games (blocked ascending order) | **13/42 (31.0%)** *(incl. **`5/18`** vs top-3 bosses!)* | **`522.3 ± 27.8`** *(+45.8 Elo vs frozen!)* | — | 230.2 ms / 851 ms |
| **Voyager One — Persistent Interleaved (`rtl_live`)** | Continuous context-switching across exact same 42 maps (never same bot 2× in a row) | *running…* | *running…* | — | *running…* |

### 3. Real Failure Modes Diagnosed & Fixed Along the Way
1. **Linear Confidence Turtling (`81%` HOLD → `+33` Elo zero-retraining fix):** A 200-turn trace revealed `PowerCritic` preferred active moves on 89–97% of turns, yet linear `0.35 * (1 - conf)` taxed active moves 10× harder than saturated `power` differences. Replacing it with smooth diminishing-returns `0.10 * ln(conf)` + 15% ship-share cut match lengths by ~150 turns.
2. **100%-Winner Memory Collapse (Caught Live in the GUI!):** Watching Game 1 live revealed `PowerCritic` stuck at `+1.00` while losing badly — caused by `seed_from_replays()` initially seeding only winner POVs (`100% win = 1`). Fixing seeding & ingestion to exact 50/50 win/loss balance, adding counter-balanced global rehearsal + single-class `win_bce` damping, and switching to RL time-discounted territory/production value targets restored `corr(power, ship_share) = +0.73` with zero collapse.

---

## Quickstart — Launch the Interactive RTL Neural Life Lab

Requires Python 3.11+ with PyTorch (CUDA optional) and `kaggle_environments` (uses stdlib `tkinter` — zero extra GUI dependencies).

### 1. Open the Game-Like Visual Lab (Main Menu, Voyager One, 3-Choice Draft & Queue)
```powershell
.venv\Scripts\python rtl_gui.py
```
From the Main Menu you can **Continue Voyager One** (`checkpoints/rtl_agent.pt`), **Birth Voyager Two** (fresh independent life under `checkpoints/lives/`), and steer every match via **Random Pool Checkboxes**, **3-Choice Challenger Draft**, or a live-editable **Custom Queue**.

### 2. Run Headless Life Sessions or Benchmarks
```powershell
# Headless real-time life + 4-stage sleep loop:
.venv\Scripts\python realtime.py --games 20 --candidates 20 --opponents economist,lead-sniper,subham_v14,subham_v16,ow_proto

# Benchmark consolidated (frozen) post-life weights:
.venv\Scripts\python functions\eval_bots.py --mode rtl --rtl-ckpt checkpoints\rtl_agent.pt --opponents economist,lead-sniper,exact_tactician,subham_v14,subham_v16,ow_proto,erdem_cmaes --games 6 --games-4p 0 --candidates 20 --no-save-replays

# Benchmark with active test-time real-time adaptation (add --rtl-live-persist to carry adaptations across games):
.venv\Scripts\python functions\eval_bots.py --mode rtl_live --rtl-ckpt checkpoints\rtl_agent.pt --rtl-memory checkpoints\rtl_memory_index.pt --opponents economist,lead-sniper,exact_tactician,subham_v14,subham_v16,ow_proto,erdem_cmaes --games 6 --games-4p 0 --candidates 20 --no-save-replays
```

See [RTL_ARCHITECTURE.md](RTL_ARCHITECTURE.md) for the complete technical architecture & diagnostics, [COMMANDS.md](COMMANDS.md) for all training/data scripts, and [DATASET_CARD.md](DATASET_CARD.md) for the replay feature schema.
