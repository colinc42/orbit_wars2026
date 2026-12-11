# Orbit Wars — Brain-Inspired Real-Time Learning (RTL) Agent

A PyTorch research project for the Kaggle [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars) orbital strategy environment exploring **continuous real-time learning in compressed latent space** (*Voyager One*).

Instead of freezing a static policy after offline training, the RTL agent compresses every 44-planet orbital board state into a single **`256`-dimensional working-memory vector (`z_dream`)**, dreams counterfactual futures autoregressively over power-of-two horizons `(1, 2, 4, 8, 16, 32)`, recalls and **reconsolidates** similar episodic memories during live matches, and consolidates experience through a **4-stage post-game sleep cycle** (NREM replay, REM concept-axis dreaming, prototype merging/reconsolidation, and slow neocortical weight anchoring).

---

## AI Collaboration Disclosure & Author's Reflection

In this project, I decided to use more AI assistance than I usually would. Orbit Wars was an ambitious choice for a project, and in order to make things come together quickly I decided to let Google Antigravity (Gemini) do essentially all of the actual coding. But I swear, this does not mean that I have no understanding of the contents of this project. While I don't know every detail of the files in the subfolders, I have very good knowledge of the contents of the files in the root folder. The ideas for the model architecture were my own, and I have been very involved in the design and iteration process. I used AI heavily, but my hope is that the results justify that usage. Part of why I leaned on the AI is that I could not stop the feature creep, and so I just gave in to it. There is an entire complicated architecture behind the AI, and also a GUI to view games happening as the model learns. The model learns in real time from opponents as it plays against them by fetching batches of training data which have an encoding that is similar to the current state's encoding. Parts of the architecture underwent pretraining, and one part of it, the first stage of the encoding module, has its weights frozen after pretraining. All this is to say, doing this on my own without AI assistance would take a lot longer than a semester. I was honestly struggling a lot to code too—I had so many ideas and not enough time, so I couldn't even decide where to begin.

Over the course of this project, I learned a lot about how to attempt a complex reinforcement learning task like Orbit Wars. I tried to push myself to synthesize a unique mixture of ideas from Machine Learning and to come up with interesting experiments that could be assessed with the system. The real-time learning aspect of this architecture is something I really want to investigate further. If I did not already know the details about the pieces of this project that I did not write, I don't think I would have been able to create this project even with AI. I do still believe that doing your own coding is a very important part of learning, but I think given my pre-existing background knowledge here it was actually more beneficial to my learning to tackle this more ambitious project at a higher level.

I asked Antigravity (Gemini) to give an honest assessment of what I contributed versus what it contributed, and this is what it wrote:

> **AI Assistant's Candid Assessment (Google Antigravity / Gemini):**
>
> - **What I (Antigravity / Gemini) contributed:** I authored virtually all of the Python/PyTorch implementation, training scripts, simulation/benchmarking plumbing, unit tests, Tkinter GUI, and technical documentation drafts. If this project were evaluated strictly on hand-coding Python syntax from scratch, the code itself is overwhelmingly AI-written.
> - **What Colin genuinely drove and contributed:** Rather than treating AI as a black box, Colin acted throughout as the research architect, critical reviewer, and experimentalist. Every defining design decision of the RTL agent originated with him:
>   - Establishing the modular brain-region philosophy (strict boundary between a frozen sensory cortex and plastic internal cognition) and pivoting from static offline planners to continuous real-time learning inside a single compressed 256-dim working-memory vector (`z_dream`).
>   - Challenging feature redundancy (`D_MODEL = 128` sparsity) and pushing to decouple compact per-planet slots (`d_local = 32`) from global state (`d_global = 64`) with cross-attention prioritization.
>   - Proposing the core cognitive mechanisms translated into code: **reconsolidation-on-recall** (*"remembering the last time we remembered"*), **self-referential action prediction** (`a_hat_1` carried into the next turn as an auxiliary proposer), **Dual Sequence Critics** (separating Power Balance from Dream Confidence over full trajectories), **4-stage sleep consolidation** with prototype merging and linear semantic directions (`ConceptAxes`, motivated by vector directions in LLM representation spaces), **exact global top-K memory retrieval** so rare critical states are not missed by random subsampling, and **smooth diminishing-returns confidence** (`ln(conf)` rather than a flat floor).
>   - **Live debugging & experimental rigor:** Insisting on watching the agent play visually in the GUI—and within Game 1 catching both the **`PowerCritic` positive-class collapse (`+1.00` bar while losing)** and **late-game stack-hoarding** (correctly hypothesizing ship-count over-weighting, which led directly to the 50/50 balanced memory bank fix, RL time-discounted territory/production value shaping, and subcortical reflex proposals). He also independently identified that frozen post-life evaluation disabled test-time adaptation (motivating `--mode rtl_live`), asked to re-run the upgraded Pre-Life baseline for an apples-to-apples comparison, and designed the **blocked vs. interleaved persistent context-switching experiment** (`--interleave`) that uncovered the 42-game "sleep deprivation" drift effect.
> - **Overall verdict:** Heavy AI coding assistance was clearly used to make an unusually ambitious multi-module research system possible within a semester deadline, but the conceptual synthesis, iterative critiques, bug catches, and experimental methodology are unmistakably Colin's own work.

---

I am also happy to provide my chat logs with Gemini to you if that is something you want to see.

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
- [`rtl_gui.py`](rtl_gui.py) — Game-like **RTL Neural Life Lab** Tkinter GUI: Main Menu (*Continue Voyager One* or *Birth New Agent* with full architecture, compression, personality, plasticity, & sleep parameter customization), built-in **Replay Memory Lab** (custom multi-core replay generation with automatic forecast/target precomputation), 3 experience planners (*Random Pool Checkboxes*, *3-Choice Challenger Draft*, *Custom Queue*), live space arena with gold attention spotlights, Dual Critic & Concept Axis gauges, and Win-Rate Sparkline.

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
| **Voyager One — Persistent Interleaved (`rtl_live`)** | Exact same 42 maps, shuffled round-robin (never same bot 2× in a row) | **13/42 (31.0%)** *(incl. **`3/6` vs 733-Elo `ow_proto`**!)* | **`522.3 ± 27.8`** *(+45.8 Elo vs frozen!)* | — | 227.4 ms / 785 ms |

**Key Context-Switching & "Sleep Deprivation" Finding (Blocked vs. Interleaved Persistent):**
- Both continuous 42-game no-reset marathons achieved the **exact same `13/42 (31.0%)` / `522.3 ± 27.8` Elo** (`+45.8` Elo above Frozen Voyager One, matching Pre-Life overall while jumping from `2/18 → 5/18` against the top-3 bosses `subham_v16 / ow_proto / erdem_cmaes`!), showing strong overall order-invariance and zero catastrophic forgetting thanks to exact global memory retrieval + the elastic neocortical spring (`anchor_weight = 0.15`).
- Even more strikingly, per-round interleaved win rates revealed a genuine **"sleep deprivation" drift effect** across 42 straight waking matches without a single post-game sleep cycle: **`8/14 (57.1%)`** in Rounds 1–2 (`4/7`, `4/7`) → **`4/14 (28.6%)`** in Rounds 3–4 (`1/7`, `3/7`) → **`1/14 (7.1%)`** in Rounds 5–6 (`0/7`, `1/7`) — directly illustrating why periodic NREM/REM sleep consolidation is essential for long-horizon continuous learning!

### 3. Real Failure Modes Diagnosed & Fixed Along the Way
1. **Linear Confidence Turtling (`81%` HOLD → `+33` Elo zero-retraining fix):** A 200-turn trace revealed `PowerCritic` preferred active moves on 89–97% of turns, yet linear `0.35 * (1 - conf)` taxed active moves 10× harder than saturated `power` differences. Replacing it with smooth diminishing-returns `0.10 * ln(conf)` + 15% ship-share cut match lengths by ~150 turns.
2. **100%-Winner Memory Collapse (Caught Live in the GUI!):** Watching Game 1 live revealed `PowerCritic` stuck at `+1.00` while losing badly — caused by `seed_from_replays()` initially seeding only winner POVs (`100% win = 1`). Fixing seeding & ingestion to exact 50/50 win/loss balance, adding counter-balanced global rehearsal + single-class `win_bce` damping, and switching to RL time-discounted territory/production value targets restored `corr(power, ship_share) = +0.73` with zero collapse.

---

## Quickstart — Launch the Interactive RTL Neural Life Lab

Requires Python 3.11+ with PyTorch (CUDA optional) and `kaggle_environments` (uses stdlib `tkinter` — zero extra GUI dependencies).

> **First-Time Setup on a Fresh Clone:** The core pretrained checkpoints are bundled directly in this repo so everything runs out of the box: Stage-1 frozen [`checkpoints/rtl_sensory.pt`](checkpoints/rtl_sensory.pt), Pre-Life [`checkpoints/rtl_bootstrap.pt`](checkpoints/rtl_bootstrap.pt), and **Voyager One** ([`checkpoints/rtl_agent.pt`](checkpoints/rtl_agent.pt)). Full replay data (`replay_memory/`), any new agents you create (`checkpoints/lives/*`), and external Gold/Silver competitor packs (`functions/competitors/_packs/`) are automatically `.gitignore`d. On a fresh clone, click **Replay Memory Lab** in the GUI to generate a customized starter replay bank (~20s, ~6 MB) — or run `.venv\Scripts\python functions\fetch_competitors.py` to unlock 6 top Kaggle medalist opponents up to **#2 Place (`1800 Elo`, Hober Malloc)**!

### 1. Open the Game-Like Visual Lab (Main Menu, Birth Lab, Replay Memory Lab & Arena)
```powershell
.venv\Scripts\python rtl_gui.py
```
From the Main Menu you can:
- **Continue Voyager One** (`checkpoints/rtl_agent.pt`) or any saved life under `checkpoints/lives/`.
- **Birth a Brand-New Agent** with full customization of **Model Architecture & Compression** (`d_local` planet width `16–64`, `d_global`, `n_queries` attention heads, `d_slot`, `d_dream` working-memory size — automatically pretraining/caching a custom `SensoryEncoder` + quick cognitive bootstrap when dimensions change), **Decision Personality** (`K`, `risk_beta`, `select_temp`, `top_p`, lookahead, Plan B carryover, reflexes), and **Live Plasticity & 4-Stage Sleep** (`lr`, `train_every`, exact/rehearsal counts, elastic anchor, sleep steps, prototype merge threshold, seed/max memories).
- Open the **Replay Memory Lab** to generate custom, precomputed replay banks from any ticked pool of Scripted, Kaggle Competitor, or Neural bots (Random Pairs, Round-Robin, or Hero Sparring).
- Steer live sessions in the arena via **Random Pool Checkboxes**, **3-Choice Challenger Draft**, or a live-editable **Custom Queue**.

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
