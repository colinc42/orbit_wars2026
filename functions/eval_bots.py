"""Benchmark neural & scripted agents against Kaggle competitors, save replays, and estimate Kaggle Elo/rank.

Every benchmark game is automatically appended to `replay_memory/` (along with its
forecast and action targets) unless `--no-save-replays` is passed.

Usage:
  # 1. Calibrate the competitor Elo ladder once (saved to functions/competitors/elo_anchors.json):
  .venv\\Scripts\\python functions\\eval_bots.py --calibrate-elo --games 6 --workers 6 --no-save-replays

  # 2. Benchmark our Graph-Approach LGN-V1 Planner vs. the full calibrated ladder (or top tier):
  .venv\\Scripts\\python functions\\eval_bots.py --mode graph_planner --pool competitors --games 6
  .venv\\Scripts\\python functions\\eval_bots.py --mode graph_planner --pool top --games 8 --no-save-replays

  # 3. Benchmark the Planner-Approach Latent Lookahead Planner or Reactive policy:
  .venv\\Scripts\\python functions\\eval_bots.py --mode planner --pool competitors --games 6
  .venv\\Scripts\\python functions\\eval_bots.py --mode reactive --pool top --games 6 --no-save-replays

  # 4. Head-to-head neural-vs-neural (e.g. graph_planner vs. planner):
  .venv\\Scripts\\python functions\\eval_bots.py --mode graph_planner --opponents planner --games 12 --games-4p 0 --no-save-replays
"""

import argparse
import datetime
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from functions.competitors import (
    ANCHORS_FILE,
    DEFAULT_ANCHOR_ELO,
    DEFAULT_ANCHOR_NAME,
    KAGGLE_FINAL_ANCHORS,
    estimate_agent_elo,
    estimate_kaggle_standing,
    fit_calibrated_elos,
    list_competitors,
    load_elo_ladder,
    save_elo_anchors,
)
from functions.fastsim import FastGame, as_callable
from functions.generate_custom_replays import (
    CKPT_DIR,
    DEFAULT_REPLAYS,
    GRAPH_CKPT_DIR,
    GRAPH_NEURAL_SPECS,
    NEURAL_SPECS,
    RTL_CKPT_PATH,
    RTL_MEMORY_PATH,
    RTL_NEURAL_SPECS,
    build_agent,
)
from functions.replay import append_replay, next_replay_index, play_and_record

SCRIPTED_OPPONENTS = (
    "random",
    "starter",
    "nearest-sniper",
    "turtle",
    "doomstack",
    "weakest-first",
    "economist",
    "hunter",
    "comet-chaser",
    "lead-sniper",
)

# Representative scripted rungs covering low-to-mid skill tiers in the calibrated ladder
ELO_SCRIPTED_RUNGS = ("starter", "turtle", "economist", "hunter", "comet-chaser", "lead-sniper")

ALL_MODES = ("reactive", "1step", "planner", "graph_reactive", "graph_1step", "graph_planner", "rtl_reactive", "rtl", "rtl_live")

# Empirical prior ordering used only to build close-strength calibration schedules for large pools
_PRIOR_TIER = {
    "ender": 1700,
    "luca": 1640,
    "mors_v45": 1180,
    "jacklvd_v2": 1130,
    "erdem_cmaes": 860,
    "ow_proto": 800,
    "subham_v18": 690,
    "neekhil_v2": 685,
    "subham_v16": 680,
    "subham_v14": 670,
    "exact_tactician": 655,
    "ykhnkf": 630,
    "comet-chaser": 600,
    "lead-sniper": 590,
    "hunter": 555,
    "economist": 545,
    "turtle": 410,
    "azxav_bc": 320,
    "starter": 285,
    "kvatsa5": 200,
}


def competitor_pool():
    """Return ordered Elo ladder: representative scripted rungs + all competitors in functions/competitors/."""
    comps = [c for c in list_competitors() if c not in ELO_SCRIPTED_RUNGS]
    return list(ELO_SCRIPTED_RUNGS) + comps


def top_competitor_pool(elos=None, min_elo=580.0, max_count=8):
    """Return the strongest calibrated opponents (sorted high -> low) for fast high-signal eval."""
    if elos is None:
        elos, _, _ = load_elo_ladder()
    pool = competitor_pool()
    if elos:
        ranked = sorted([p for p in pool if p in elos], key=lambda n: -elos[n])
        strong = [n for n in ranked if elos[n] >= min_elo]
        chosen = strong if len(strong) >= 6 else ranked[:max_count]
        return chosen[:max_count]
    ranked = sorted(pool, key=lambda n: -_PRIOR_TIER.get(n, 1000))
    return ranked[:max_count]


def _calibration_pairs(pool, full_rr=False):
    """Build match pairs for Elo calibration.

    Uses full round-robin when `full_rr=True` or `len(pool) <= 12`. For larger pools,
    builds a strongly connected schedule: full round-robin among the top 8 bots plus
    every bot playing its 4 nearest skill neighbors on each side and key Kaggle anchors.
    """
    n = len(pool)
    if full_rr or n <= 12:
        return [(pool[i], pool[j]) for i in range(n) for j in range(i + 1, n)]

    ordered = sorted(pool, key=lambda name: (-_PRIOR_TIER.get(name, 1000), name))
    pair_set = set()

    def add(a, b):
        if a != b:
            pair_set.add((a, b) if a < b else (b, a))

    # Full round-robin among top-6 tier so the ceiling is tightly resolved
    top_k = ordered[: min(6, n)]
    for i in range(len(top_k)):
        for j in range(i + 1, len(top_k)):
            add(top_k[i], top_k[j])

    # Banded close-strength links (+/- 3 ranks): highest Fisher information p*(1-p)
    for i in range(n):
        for offset in range(1, 4):
            if i + offset < n:
                add(ordered[i], ordered[i + offset])

    # Skip-tier spine (every 2nd bot linked +5 ranks) + anchor chain to prevent multi-tier drift
    for i in range(0, n, 2):
        if i + 5 < n:
            add(ordered[i], ordered[i + 5])
    anchors = [a for a in ("ender", "luca", "mors_v45", "erdem_cmaes") if a in ordered]
    for i in range(len(anchors) - 1):
        add(anchors[i], anchors[i + 1])

    return sorted(pair_set)


def _init_cpu_worker():
    """Avoid PyTorch/BLAS OpenMP thread oversubscription across parallel calibration workers."""
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _bot_vs_bot_game(job):
    """CPU worker for parallel Elo ladder calibration."""
    name_a, name_b, seed, save_arrays = job
    fn_a, fn_b = as_callable(name_a), as_callable(name_b)
    if save_arrays:
        arrays, _, rewards, steps = play_and_record([name_a, name_b], [fn_a, fn_b], seed, source="elo_calibration")
        return name_a, name_b, rewards, steps, arrays
    game = FastGame(n_players=2, seed=seed)
    rewards = game.run([fn_a, fn_b])
    return name_a, name_b, rewards, game.step_count, None


def calibrate_elo_ladder(
    n_games_per_pair=8,
    workers=6,
    replay_root=DEFAULT_REPLAYS,
    save_replays=True,
    full_rr=False,
    merge_existing=False,
):
    """Run a parallel tournament across the competitor ladder and fit Kaggle-calibrated Elos."""
    pool = competitor_pool()
    pairs = _calibration_pairs(pool, full_rr=full_rr)

    # Optionally merge existing records from elo_anchors.json so adding new bots skips old pairs!
    tallies = {}
    if merge_existing and ANCHORS_FILE.exists():
        prev = json.loads(ANCHORS_FILE.read_text(encoding="utf-8"))
        for rec in prev.get("records", []):
            a, b = rec["a"], rec["b"]
            if a in pool and b in pool:
                key = (a, b) if a < b else (b, a)
                w_a, w_b = (rec["wins_a"], rec["wins_b"]) if a < b else (rec["wins_b"], rec["wins_a"])
                cur = tallies.setdefault(key, [0, 0, 0])
                cur[0] += int(w_a)
                cur[1] += int(w_b)
                cur[2] += int(rec.get("ties", 0))

    jobs = []
    seed = 700000
    for a, b in pairs:
        key = (a, b) if a < b else (b, a)
        existing_n = sum(tallies.get(key, [0, 0, 0]))
        tallies.setdefault(key, [0, 0, 0])
        need = max(0, n_games_per_pair - existing_n) if merge_existing else n_games_per_pair
        for k in range(need):
            # Alternate seats so map symmetry is balanced
            jobs.append((a, b, seed, save_replays) if k % 2 == 0 else (b, a, seed, save_replays))
            seed += 1
    # Interleave pairs so slow and fast bots distribute evenly across workers
    if jobs:
        rng_shuf = np.random.default_rng(42)
        jobs = [jobs[i] for i in rng_shuf.permutation(len(jobs))]

    print(
        f"Calibrating Elo ladder over {len(pool)} bots ({len(pairs)} pairs, running {len(jobs)} games"
        f"{', merging existing' if merge_existing else ''}) on {workers} workers...",
        flush=True,
    )
    next_idx = next_replay_index(replay_root) if save_replays else 0
    started = time.time()

    if jobs:
        with ProcessPoolExecutor(workers, initializer=_init_cpu_worker) as ex:
            futures = [ex.submit(_bot_vs_bot_game, j) for j in jobs]
            for done_i, fut in enumerate(as_completed(futures), start=1):
                p0, p1, rewards, steps, arrays = fut.result()
                key = (p0, p1) if p0 < p1 else (p1, p0)
                r_a, r_b = (rewards[0], rewards[1]) if p0 < p1 else (rewards[1], rewards[0])
                if r_a == 1 and r_b == 1:
                    tallies[key][2] += 1
                elif r_a == 1:
                    tallies[key][0] += 1
                elif r_b == 1:
                    tallies[key][1] += 1

                if save_replays and arrays is not None:
                    append_replay(replay_root, arrays, index=next_idx, precompute_now=True)
                    next_idx += 1

                if done_i % 10 == 0 or done_i == len(jobs):
                    print(f"  [{done_i:4d}/{len(jobs)}] elapsed {time.time() - started:.1f}s", flush=True)

    records = [(a, b, w_a, w_b, t) for (a, b), (w_a, w_b, t) in sorted(tallies.items()) if (w_a + w_b + t) > 0]
    elos, meta = fit_calibrated_elos(
        records,
        anchors=KAGGLE_FINAL_ANCHORS,
        fallback_anchor=DEFAULT_ANCHOR_NAME,
        fallback_elo=DEFAULT_ANCHOR_ELO,
    )
    save_elo_anchors(
        elos,
        records,
        anchor_name=DEFAULT_ANCHOR_NAME,
        anchor_elo=DEFAULT_ANCHOR_ELO,
        meta=meta,
    )

    anchors_used = meta.get("anchors_used", {})
    print(f"\nCalibrated Kaggle Ladder ({meta.get('calibration', 'single_anchor')}, scale={meta.get('elo_scale'):.1f}):")
    if len(anchors_used) >= 2:
        print(f"  Anchor fit across {len(anchors_used)} verified Kaggle LB teams: R^2={meta['r2']:.3f}, RMSE={meta['rmse']:.1f}")
    print(f"  {'bot':18s}  {'cal_elo':>8s}  {'kaggle_lb':>9s}  {'est_rank':>10s}  {'medal':>6s}")
    for name, rating in sorted(elos.items(), key=lambda kv: -kv[1]):
        lb_str = f"{anchors_used[name]:9.1f}" if name in anchors_used else "        -"
        st = estimate_kaggle_standing(rating)
        rank_str = f"~#{st['rank']:,d}" if st else "-"
        medal_str = st["medal"] if st and st["medal"] != "None" else "-"
        print(f"  {name:18s}  {rating:8.1f}  {lb_str}  {rank_str:>10s}  {medal_str:>6s}")
    return elos


class _TimedWrapper:
    """Thin timing wrapper around a callable agent to collect per-turn latency diagnostics."""

    def __init__(self, fn):
        self.fn = fn
        self.turn_ms = []
        self.overage_s = 0.0

    def reset(self, seed=None):
        if hasattr(self.fn, "reset"):
            self.fn.reset(seed=seed)

    def __call__(self, obs, config=None):
        t0 = time.perf_counter()
        out = self.fn(obs, config)
        dt = time.perf_counter() - t0
        self.turn_ms.append(dt * 1000.0)
        if dt > 1.0:
            self.overage_s += dt - 1.0
        return out


def _resolve_opponent(name, n_players, args=None, cache=None):
    """Resolve an opponent spec — supports scripted bots, Kaggle competitors, AND neural models."""
    if name in NEURAL_SPECS:
        device = args.device if args is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        cands = args.candidates if args is not None else 16
        horizon = getattr(args, "horizon", 3) if args is not None else 3
        pdir = getattr(args, "planner_ckpt_dir", CKPT_DIR) if args is not None else CKPT_DIR
        gdir = getattr(args, "graph_ckpt_dir", GRAPH_CKPT_DIR) if args is not None else GRAPH_CKPT_DIR
        rpath = getattr(args, "rtl_ckpt", RTL_CKPT_PATH) if args is not None else RTL_CKPT_PATH
        return build_agent(
            name,
            n_players=n_players,
            device=device,
            candidates=cands,
            ckpt_dir=pdir,
            graph_ckpt_dir=gdir,
            rtl_ckpt=rpath,
            horizon=horizon,
            cache=cache,
        )
    return as_callable(name)


def play_2p_match(
    agent,
    agent_label,
    opponent_name,
    n_games=10,
    seed_offset=100000,
    replay_root=DEFAULT_REPLAYS,
    save_replays=True,
    next_idx_box=None,
    args=None,
    opp_cache=None,
    stats_out=None,
    seat_offset=0,
):
    """Play `n_games` 2-player matches (alternating seats), optionally recording each to replay_memory/."""
    wins = losses = ties = 0
    s0_w = s0_g = s1_w = s1_g = 0
    total_steps = 0
    all_turn_ms = []
    max_overage_s = 0.0

    for i in range(n_games):
        seat = (i + seat_offset) % 2
        opp = _resolve_opponent(opponent_name, 2, args=args, cache=opp_cache)
        seed = seed_offset + i
        timed_agent = _TimedWrapper(agent)
        names = [agent_label, opponent_name] if seat == 0 else [opponent_name, agent_label]
        callables = [timed_agent, opp] if seat == 0 else [opp, timed_agent]

        if save_replays:
            arrays, _, rewards, steps = play_and_record(names, callables, seed, source="benchmark")
            idx = next_idx_box[0] if next_idx_box is not None else None
            row = append_replay(replay_root, arrays, index=idx, precompute_now=True)
            if next_idx_box is not None:
                next_idx_box[0] = row["index"] + 1
        else:
            timed_agent.reset(seed=seed)
            if hasattr(opp, "reset"):
                opp.reset(seed=seed)
            game = FastGame(n_players=2, seed=seed)
            rewards = game.run(callables)
            steps = game.step_count

        total_steps += steps
        all_turn_ms.extend(timed_agent.turn_ms)
        max_overage_s = max(max_overage_s, timed_agent.overage_s)

        if seat == 0:
            s0_g += 1
        else:
            s1_g += 1

        if rewards[seat] == 1 and rewards[1 - seat] == 1:
            ties += 1
        elif rewards[seat] == 1:
            wins += 1
            if seat == 0:
                s0_w += 1
            else:
                s1_w += 1
        else:
            losses += 1

    if stats_out is not None:
        stats_out.update(
            {
                "seat0_wins": s0_w,
                "seat0_games": s0_g,
                "seat1_wins": s1_w,
                "seat1_games": s1_g,
                "avg_ms": float(np.mean(all_turn_ms)) if all_turn_ms else 0.0,
                "p95_ms": float(np.percentile(all_turn_ms, 95)) if all_turn_ms else 0.0,
                "max_ms": float(max(all_turn_ms)) if all_turn_ms else 0.0,
                "max_overage_s": float(max_overage_s),
                "turn_ms": all_turn_ms,
            }
        )
    return wins, losses, ties, total_steps / max(n_games, 1)


def _rank_4p(rewards, scores, seat):
    """Return 1-indexed placement (1=best, 4=worst) for `seat` from final rewards + ship scores."""
    order = sorted(range(len(rewards)), key=lambda i: (rewards[i], scores[i]), reverse=True)
    # Handle ties fairly by averaging tied ranks
    my_key = (rewards[seat], scores[seat])
    tied_positions = [pos + 1 for pos, idx in enumerate(order) if (rewards[idx], scores[idx]) == my_key]
    return sum(tied_positions) / len(tied_positions)


def play_4p_match(
    agent,
    agent_label,
    opponents=("lead-sniper", "economist", "comet-chaser"),
    n_games=12,
    seed_offset=200000,
    replay_root=DEFAULT_REPLAYS,
    save_replays=True,
    next_idx_box=None,
    args=None,
    opp_cache=None,
    stats_out=None,
):
    """Play `n_games` 4-player matches rotating through all 4 seats, optionally recording to replay_memory/."""
    wins = 0
    podiums = 0
    placements = []

    for i in range(n_games):
        seat = i % 4
        seed = seed_offset + i
        opps = [_resolve_opponent(name, 4, args=args, cache=opp_cache) for name in opponents]
        names = list(opponents[:seat]) + [agent_label] + list(opponents[seat:])
        callables = opps[:seat] + [agent] + opps[seat:]

        if save_replays:
            arrays, _, rewards, _ = play_and_record(names, callables, seed, source="benchmark")
            idx = next_idx_box[0] if next_idx_box is not None else None
            row = append_replay(replay_root, arrays, index=idx, precompute_now=True)
            if next_idx_box is not None:
                next_idx_box[0] = row["index"] + 1
            # Extract final ship counts from recorded last state for placement tiebreaking
            final_p = arrays["planets"][-1]
            final_f = arrays["fleets"][-1]
            scores = [0] * 4
            for p in final_p:
                if int(p[1]) >= 0:
                    scores[int(p[1])] += int(p[5])
            for f in final_f:
                if int(f[1]) >= 0:
                    scores[int(f[1])] += int(f[6])
        else:
            if hasattr(agent, "reset"):
                agent.reset(seed=seed)
            for o in opps:
                if hasattr(o, "reset"):
                    o.reset(seed=seed)
            game = FastGame(n_players=4, seed=seed)
            rewards = game.run(callables)
            scores = game.scores()

        place = _rank_4p(rewards, scores, seat)
        placements.append(place)
        if rewards[seat] == 1:
            wins += 1
        if place <= 2.0:
            podiums += 1

    if stats_out is not None:
        stats_out.update(
            {
                "wins": wins,
                "podiums": podiums,
                "games": n_games,
                "avg_place": float(np.mean(placements)) if placements else 2.5,
            }
        )
    return wins


def make_agent(mode, n_players, args, cache=None):
    """Construct our evaluated neural agent for any supported `--mode`."""
    return build_agent(
        mode,
        n_players=n_players,
        device=args.device,
        candidates=args.candidates,
        ckpt_dir=args.planner_ckpt_dir,
        graph_ckpt_dir=args.graph_ckpt_dir,
        rtl_ckpt=args.rtl_ckpt,
        rtl_memory=args.rtl_memory,
        rtl_live_persist=args.rtl_live_persist,
        rtl_train_every=args.rtl_train_every,
        replays=args.replays,
        horizon=args.horizon,
        threshold=args.threshold,
        rollout_policy=args.rollout_policy,
        cache=cache,
    )


def _default_4p_opponents(elos):
    """Pick a strong, diverse 3-bot 4P FFA lobby from available competitors."""
    avail = set(list_competitors())
    preferred_trios = [
        ("luca", "mors_v45", "subham_v16"),
        ("jacklvd_v2", "mors_v45", "subham_v16"),
        ("subham_v16", "subham_v14", "lead-sniper"),
    ]
    for trio in preferred_trios:
        if all(name in avail or name in SCRIPTED_OPPONENTS for name in trio):
            return trio
    return ("lead-sniper", "economist", "comet-chaser")


def _append_history(mode, record, args):
    if mode in GRAPH_NEURAL_SPECS:
        base = Path(args.graph_ckpt_dir)
    elif mode in RTL_NEURAL_SPECS:
        base = Path(args.rtl_ckpt).parent
    else:
        base = Path(args.planner_ckpt_dir)
    hist_path = base / "benchmark_history.jsonl"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return hist_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=ALL_MODES, default="planner")
    ap.add_argument("--pool", choices=("competitors", "top", "scripted", "all"), default="competitors")
    ap.add_argument("--opponents", default="", help="comma-separated custom opponent list (supports neural specs too)")
    ap.add_argument("--opponents-4p", default="", help="optional 3 comma-separated opponents for 4P FFA")
    ap.add_argument("--games", type=int, default=8, help="games per 2p opponent matchup")
    ap.add_argument("--games-4p", type=int, default=8, help="4-player free-for-all games (0 to skip)")
    ap.add_argument("--candidates", type=int, default=16, help="K candidate plans for lookahead modes")
    ap.add_argument("--horizon", type=int, default=3, help="imagined rollout depth for graph_planner")
    ap.add_argument("--planner-ckpt-dir", default=str(CKPT_DIR), help="checkpoint directory for planner/1step/reactive modes")
    ap.add_argument("--graph-ckpt-dir", default=str(GRAPH_CKPT_DIR), help="checkpoint directory for graph_* modes")
    ap.add_argument("--rtl-ckpt", default=str(RTL_CKPT_PATH), help="checkpoint file for rtl/rtl_reactive/rtl_live modes")
    ap.add_argument("--rtl-memory", default=str(RTL_MEMORY_PATH), help="episodic memory index for rtl_live mode")
    ap.add_argument("--rtl-live-persist", action="store_true", help="with --mode rtl_live: carry weight adaptations across games instead of resetting each game")
    ap.add_argument("--rtl-train-every", type=int, default=2, help="with --mode rtl_live: live adaptation step every N turns")
    ap.add_argument("--interleave", action="store_true", help="play 1 match per opponent per shuffled round (never same bot twice in a row) on exact same seeds/seats")
    ap.add_argument("--rollout-policy", action="store_true", help="graph_planner: use greedy policy continuation")
    ap.add_argument("--threshold", type=float, default=None, help="reactive modes: hard gate threshold")
    ap.add_argument("--replays", default=str(DEFAULT_REPLAYS), help="replay_memory folder for saving benchmark games")
    ap.add_argument("--no-save-replays", action="store_true", help="do not record benchmark games into replay_memory/")
    ap.add_argument("--log-history", action="store_true", help="append summary JSON line to checkpoints/benchmark_history.jsonl")
    ap.add_argument("--calibrate-elo", action="store_true", help="run bot-vs-bot calibration tournament & update elo_anchors.json")
    ap.add_argument("--merge", action="store_true", help="with --calibrate-elo: keep existing elo_anchors.json games and only play missing pairs")
    ap.add_argument("--full-rr", action="store_true", help="with --calibrate-elo: run full all-pairs round-robin")
    ap.add_argument("--workers", type=int, default=6, help="parallel CPU workers for --calibrate-elo")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    save_replays = not args.no_save_replays
    if args.calibrate_elo:
        calibrate_elo_ladder(
            n_games_per_pair=args.games,
            workers=args.workers,
            replay_root=args.replays,
            save_replays=save_replays,
            full_rr=args.full_rr,
            merge_existing=args.merge,
        )
        return

    elos, elo_scale, elo_meta = load_elo_ladder()
    if args.opponents:
        opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]
    elif args.pool == "competitors":
        pool = competitor_pool()
        opponents = sorted(pool, key=lambda n: -elos.get(n, _PRIOR_TIER.get(n, 0)))
    elif args.pool == "top":
        opponents = top_competitor_pool(elos)
    elif args.pool == "scripted":
        opponents = list(SCRIPTED_OPPONENTS)
    else:
        seen = set()
        combined = [o for o in competitor_pool() + list(SCRIPTED_OPPONENTS) if not (o in seen or seen.add(o))]
        opponents = sorted(combined, key=lambda n: -elos.get(n, _PRIOR_TIER.get(n, 0)))

    shared_cache = {}
    agent_2p = make_agent(args.mode, 2, args, cache=shared_cache)
    next_idx_box = [next_replay_index(args.replays)] if save_replays else None
    start_idx = next_idx_box[0] if next_idx_box else 0

    is_reactive = args.mode in ("reactive", "graph_reactive", "rtl_reactive")
    desc = f"mode={args.mode}"
    if not is_reactive:
        desc += f", K={args.candidates}"
        if args.mode == "graph_planner":
            desc += f", H={args.horizon}"
        elif args.mode == "rtl_live":
            desc += f", train_every={args.rtl_train_every}, {'persist' if args.rtl_live_persist else 'reset_per_game'}"
    if args.interleave:
        desc += ", interleaved"

    print(f"Benchmarking ({desc}, {args.games} games/bot, save_replays={save_replays}) on {args.device}:")
    print(
        f"  {'opponent':16s}  {'opp_elo':>7s}  {'wins':>8s}  {'win%':>6s}  {'ties':>4s}  "
        f"{'s0/s1':>7s}  {'turns':>6s}  {'ms/t (max)':>12s}"
    )

    started = time.time()
    total_w = total_g = total_s0_w = total_s0_g = total_s1_w = total_s1_g = 0
    all_turn_ms = []
    worst_overage_s = 0.0
    elo_results = []
    per_opp_summary = {}

    if args.interleave and len(opponents) > 1:
        import random as _rnd

        rng = _rnd.Random(42)
        acc = {
            name: {
                "w": 0, "l": 0, "t": 0, "s0_w": 0, "s0_g": 0, "s1_w": 0, "s1_g": 0,
                "steps": 0.0, "turn_ms": [], "max_overage_s": 0.0,
            }
            for name in opponents
        }
        prev_last = None
        for g in range(args.games):
            order = list(opponents)
            for _ in range(16):
                rng.shuffle(order)
                if order[0] != prev_last:
                    break
            prev_last = order[-1]
            r_wins = 0
            for name in order:
                st = {}
                w, l, t, avg_len = play_2p_match(
                    agent_2p,
                    args.mode,
                    name,
                    n_games=1,
                    seed_offset=100000 + g,
                    replay_root=args.replays,
                    save_replays=save_replays,
                    next_idx_box=next_idx_box,
                    args=args,
                    opp_cache=shared_cache,
                    stats_out=st,
                    seat_offset=g,
                )
                a = acc[name]
                a["w"] += w
                a["l"] += l
                a["t"] += t
                a["s0_w"] += st["seat0_wins"]
                a["s0_g"] += st["seat0_games"]
                a["s1_w"] += st["seat1_wins"]
                a["s1_g"] += st["seat1_games"]
                a["steps"] += avg_len
                a["turn_ms"].extend(st["turn_ms"])
                a["max_overage_s"] = max(a["max_overage_s"], st["max_overage_s"])
                r_wins += w
            print(f"  [interleaved round {g + 1}/{args.games}] {r_wins}/{len(order)} wins | order: {', '.join(order)}", flush=True)

        for name in opponents:
            a = acc[name]
            w, l, t = a["w"], a["l"], a["t"]
            avg_len = a["steps"] / max(args.games, 1)
            avg_ms_o = float(np.mean(a["turn_ms"])) if a["turn_ms"] else 0.0
            max_ms_o = float(max(a["turn_ms"])) if a["turn_ms"] else 0.0
            total_w += w
            total_g += args.games
            total_s0_w += a["s0_w"]
            total_s0_g += a["s0_g"]
            total_s1_w += a["s1_w"]
            total_s1_g += a["s1_g"]
            all_turn_ms.extend(a["turn_ms"])
            worst_overage_s = max(worst_overage_s, a["max_overage_s"])
            elo_results.append((name, w, l, t))
            per_opp_summary[name] = {"wins": w, "losses": l, "ties": t, "avg_turns": round(avg_len, 1)}

            opp_elo_str = f"{elos[name]:7.0f}" if name in elos else "      -"
            seat_str = f"{a['s0_w']}/{a['s1_w']}"
            ms_str = f"{avg_ms_o:5.1f} ({max_ms_o:4.0f})"
            print(
                f"  {name:16s}  {opp_elo_str}  {w:3d}/{args.games:<4d}  {100 * w / args.games:5.1f}%  {t:4d}  "
                f"{seat_str:>7s}  {avg_len:6.1f}  {ms_str:>12s}",
                flush=True,
            )
    else:
        for name in opponents:
            st = {}
            w, l, t, avg_len = play_2p_match(
                agent_2p,
                args.mode,
                name,
                n_games=args.games,
                replay_root=args.replays,
                save_replays=save_replays,
                next_idx_box=next_idx_box,
                args=args,
                opp_cache=shared_cache,
                stats_out=st,
            )
            total_w += w
            total_g += args.games
            total_s0_w += st["seat0_wins"]
            total_s0_g += st["seat0_games"]
            total_s1_w += st["seat1_wins"]
            total_s1_g += st["seat1_games"]
            all_turn_ms.extend(st["turn_ms"])
            worst_overage_s = max(worst_overage_s, st["max_overage_s"])
            elo_results.append((name, w, l, t))
            per_opp_summary[name] = {"wins": w, "losses": l, "ties": t, "avg_turns": round(avg_len, 1)}

            opp_elo_str = f"{elos[name]:7.0f}" if name in elos else "      -"
            seat_str = f"{st['seat0_wins']}/{st['seat1_wins']}"
            ms_str = f"{st['avg_ms']:5.1f} ({st['max_ms']:4.0f})"
            print(
                f"  {name:16s}  {opp_elo_str}  {w:3d}/{args.games:<4d}  {100 * w / args.games:5.1f}%  {t:4d}  "
                f"{seat_str:>7s}  {avg_len:6.1f}  {ms_str:>12s}",
                flush=True,
            )

    print(f"  {'OVERALL 2P':16s}           {total_w:3d}/{total_g:<4d}  {100 * total_w / max(total_g, 1):5.1f}%")
    if total_s0_g and total_s1_g:
        print(
            f"  Seat balance:     Seat 0 = {total_s0_w}/{total_s0_g} ({100 * total_s0_w / total_s0_g:.1f}%)  |  "
            f"Seat 1 = {total_s1_w}/{total_s1_g} ({100 * total_s1_w / total_s1_g:.1f}%)"
        )
    if all_turn_ms:
        avg_ms = float(np.mean(all_turn_ms))
        p95_ms = float(np.percentile(all_turn_ms, 95))
        max_ms = float(max(all_turn_ms))
        safety = "OK" if max_ms < 1000.0 else f"WARNING: >1s spike (max overage/game = {worst_overage_s:.1f}s / 60s)"
        print(f"  Turn latency:     avg={avg_ms:.1f}ms, p95={p95_ms:.1f}ms, max={max_ms:.0f}ms  [{safety}]")

    est_elo = se = float("nan")
    standing = None
    if elos:
        est_elo, se = estimate_agent_elo(elo_results, elos, elo_scale=elo_scale)
        if est_elo == est_elo:  # not NaN
            lo, hi = est_elo - 1.96 * se, est_elo + 1.96 * se
            cal_kind = elo_meta.get("calibration", "single_anchor")
            print(f"  ESTIMATED ELO:    {est_elo:.1f} +/- {se:.1f}  (95% CI: [{lo:.0f}, {hi:.0f}], {cal_kind})")
            standing = estimate_kaggle_standing(est_elo)
            if standing is not None:
                st_lo = estimate_kaggle_standing(lo)
                st_hi = estimate_kaggle_standing(hi)
                ci_ranks = f"  [95% CI: #{st_hi['rank']:,d} - #{st_lo['rank']:,d}]" if (st_lo and st_hi) else ""
                medal_tag = f", {standing['medal']} Medal" if standing["medal"] != "None" else ""
                print(
                    f"  EST. KAGGLE RANK: ~#{standing['rank']:,d} / {standing['total_teams']:,d} "
                    f"(Top {standing['top_pct']:.2f}%{medal_tag}){ci_ranks}"
                )
    else:
        print("  (Run `eval_bots.py --calibrate-elo` once to enable Elo & Kaggle rank estimation.)")

    stats_4p = {}
    if args.games_4p > 0:
        if args.opponents_4p:
            opps_4p = tuple(s.strip() for s in args.opponents_4p.split(",") if s.strip())
            if len(opps_4p) != 3:
                ap.error("--opponents-4p must specify exactly 3 comma-separated opponents")
        else:
            opps_4p = _default_4p_opponents(elos)
        agent_4p = make_agent(args.mode, 4, args, cache=shared_cache)
        w4 = play_4p_match(
            agent_4p,
            args.mode,
            opponents=opps_4p,
            n_games=args.games_4p,
            replay_root=args.replays,
            save_replays=save_replays,
            next_idx_box=next_idx_box,
            args=args,
            opp_cache=shared_cache,
            stats_out=stats_4p,
        )
        print(
            f"  4P FFA vs {list(opps_4p)}: {w4}/{args.games_4p} wins ({100 * w4 / args.games_4p:5.1f}%, chance=25.0%), "
            f"podium={stats_4p['podiums']}/{args.games_4p} ({100 * stats_4p['podiums'] / args.games_4p:4.1f}%), "
            f"avg_place={stats_4p['avg_place']:.2f} (chance=2.50)"
        )

    if args.log_history:
        rec = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "mode": args.mode,
            "pool": args.pool if not args.opponents else "custom",
            "games_per_opp": args.games,
            "candidates": args.candidates if not is_reactive else 0,
            "horizon": args.horizon if args.mode == "graph_planner" else None,
            "overall_2p_winrate": round(total_w / max(total_g, 1), 4),
            "estimated_elo": None if est_elo != est_elo else est_elo,
            "elo_se": None if se != se else se,
            "est_kaggle_rank": standing["rank"] if standing else None,
            "est_kaggle_medal": standing["medal"] if standing else None,
            "avg_ms_per_turn": round(float(np.mean(all_turn_ms)), 2) if all_turn_ms else None,
            "p95_ms_per_turn": round(float(np.percentile(all_turn_ms, 95)), 2) if all_turn_ms else None,
            "max_ms_per_turn": round(float(max(all_turn_ms)), 1) if all_turn_ms else None,
            "per_opponent": per_opp_summary,
            "ffa_4p": stats_4p if stats_4p else None,
        }
        hp = _append_history(args.mode, rec, args)
        print(f"Logged benchmark run to {hp}")

    if save_replays and next_idx_box is not None:
        print(f"Saved {next_idx_box[0] - start_idx} benchmark games to {args.replays} (with forecasts & action targets).")
    print(f"Done in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
