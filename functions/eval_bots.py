"""Benchmark models against scripted & Kaggle competitor agents, save replays, and estimate Elo.

Every benchmark game is automatically appended to `replay_memory/` (along with its
forecast and action targets) unless `--no-save-replays` is passed.

Usage:
  # 1. Calibrate the competitor Elo ladder once (saved to functions/competitors/elo_anchors.json):
  .venv\\Scripts\\python functions\\eval_bots.py --calibrate-elo --games 12 --workers 6

  # 2. Benchmark our Latent Lookahead Planner against strong Kaggle competitors + estimate Elo:
  .venv\\Scripts\\python functions\\eval_bots.py --mode planner --pool competitors --games 10

  # 3. Benchmark against all scripted bots, or both pools combined:
  .venv\\Scripts\\python functions\\eval_bots.py --mode planner --pool scripted --games 10
  .venv\\Scripts\\python functions\\eval_bots.py --mode reactive --pool all --games 10
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from agent import DEFAULT_HORIZON_WEIGHTS, LatentPlannerAgent
from encoder import load_encoder
from functions.competitors import (
    DEFAULT_ANCHOR_ELO,
    DEFAULT_ANCHOR_NAME,
    estimate_agent_elo,
    fit_pool_elos,
    list_competitors,
    load_elo_anchors,
    save_elo_anchors,
)
from functions.fastsim import FastGame, as_callable
from functions.replay import append_replay, next_replay_index, play_and_record
from policy import ReactiveAgent, load_policy

CKPT_DIR = ROOT / "checkpoints"
DEFAULT_REPLAYS = ROOT / "replay_memory"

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

# Anchor rungs combined with every auto-discovered competitor in functions/competitors/
ELO_SCRIPTED_RUNGS = ("starter", "economist", "comet-chaser", "lead-sniper")


def competitor_pool():
    """Return ordered Elo ladder: key scripted rungs + all downloaded Kaggle competitors."""
    comps = [c for c in list_competitors() if c not in ELO_SCRIPTED_RUNGS]
    return list(ELO_SCRIPTED_RUNGS) + comps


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


def calibrate_elo_ladder(n_games_per_pair=10, workers=6, replay_root=DEFAULT_REPLAYS, save_replays=True):
    """Run a parallel round-robin across the competitor ladder and fit anchored MLE Elos."""
    pool = competitor_pool()
    # Pair every bot against all neighbors within 4 steps + every competitor vs every competitor
    # (full round-robin for <= 10 bots is tiny: C(9, 2) = 36 pairs).
    pairs = [(pool[i], pool[j]) for i in range(len(pool)) for j in range(i + 1, len(pool))]
    jobs = []
    seed = 700000
    for a, b in pairs:
        for k in range(n_games_per_pair):
            # Alternate seats so map symmetry is balanced
            jobs.append((a, b, seed, save_replays) if k % 2 == 0 else (b, a, seed, save_replays))
            seed += 1

    print(
        f"Calibrating Elo ladder over {len(pool)} bots ({len(pairs)} pairs x {n_games_per_pair} = {len(jobs)} games) "
        f"on {workers} workers...",
        flush=True,
    )
    tallies = {(a, b): [0, 0, 0] for a, b in pairs}  # [wins_a, wins_b, ties]
    next_idx = next_replay_index(replay_root) if save_replays else 0
    started = time.time()

    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(_bot_vs_bot_game, j) for j in jobs]
        for done_i, fut in enumerate(as_completed(futures), start=1):
            p0, p1, rewards, steps, arrays = fut.result()
            if (p0, p1) in tallies:
                a, b, r_a, r_b = p0, p1, rewards[0], rewards[1]
            else:
                a, b, r_a, r_b = p1, p0, rewards[1], rewards[0]
            if r_a == 1 and r_b == 1:
                tallies[(a, b)][2] += 1
            elif r_a == 1:
                tallies[(a, b)][0] += 1
            elif r_b == 1:
                tallies[(a, b)][1] += 1

            if save_replays and arrays is not None:
                append_replay(replay_root, arrays, index=next_idx, precompute_now=True)
                next_idx += 1

            if done_i % 20 == 0 or done_i == len(jobs):
                print(f"  [{done_i:3d}/{len(jobs)}] elapsed {time.time() - started:.1f}s", flush=True)

    records = [(a, b, w_a, w_b, t) for (a, b), (w_a, w_b, t) in tallies.items()]
    anchor = DEFAULT_ANCHOR_NAME if DEFAULT_ANCHOR_NAME in pool else pool[-1]
    elos = fit_pool_elos(records, anchor_name=anchor, anchor_elo=DEFAULT_ANCHOR_ELO)
    save_elo_anchors(elos, records, anchor_name=anchor, anchor_elo=DEFAULT_ANCHOR_ELO)

    print(f"\nCalibrated Elo Ladder (anchored at {anchor} = {DEFAULT_ANCHOR_ELO:.0f}):")
    for name, rating in sorted(elos.items(), key=lambda kv: -kv[1]):
        tag = "  <-- anchor" if name == anchor else ""
        print(f"  {name:16s}  {rating:7.1f} Elo{tag}")
    return elos


def play_2p_match(
    agent,
    agent_label,
    opponent_name,
    n_games=10,
    seed_offset=100000,
    replay_root=DEFAULT_REPLAYS,
    save_replays=True,
    next_idx_box=None,
):
    """Play `n_games` 2-player matches (alternating seats), optionally recording each to replay_memory/."""
    wins = losses = ties = 0
    total_steps = 0
    for i in range(n_games):
        seat = i % 2
        opp = as_callable(opponent_name)
        seed = seed_offset + i
        names = [agent_label, opponent_name] if seat == 0 else [opponent_name, agent_label]
        callables = [agent, opp] if seat == 0 else [opp, agent]

        if save_replays:
            arrays, _, rewards, steps = play_and_record(names, callables, seed, source="benchmark")
            idx = next_idx_box[0] if next_idx_box is not None else None
            row = append_replay(replay_root, arrays, index=idx, precompute_now=True)
            if next_idx_box is not None:
                next_idx_box[0] = row["index"] + 1
        else:
            if hasattr(agent, "reset"):
                agent.reset(seed=seed)
            game = FastGame(n_players=2, seed=seed)
            rewards = game.run(callables)
            steps = game.step_count

        total_steps += steps
        if rewards[seat] == 1 and rewards[1 - seat] == 1:
            ties += 1
        elif rewards[seat] == 1:
            wins += 1
        else:
            losses += 1
    return wins, losses, ties, total_steps / max(n_games, 1)


def play_4p_match(
    agent,
    agent_label,
    opponents=("lead-sniper", "economist", "comet-chaser"),
    n_games=12,
    seed_offset=200000,
    replay_root=DEFAULT_REPLAYS,
    save_replays=True,
    next_idx_box=None,
):
    """Play `n_games` 4-player matches rotating through all 4 seats, optionally recording to replay_memory/."""
    wins = 0
    for i in range(n_games):
        seat = i % 4
        seed = seed_offset + i
        opps = [as_callable(name) for name in opponents]
        names = list(opponents[:seat]) + [agent_label] + list(opponents[seat:])
        callables = opps[:seat] + [agent] + opps[seat:]

        if save_replays:
            arrays, _, rewards, _ = play_and_record(names, callables, seed, source="benchmark")
            idx = next_idx_box[0] if next_idx_box is not None else None
            row = append_replay(replay_root, arrays, index=idx, precompute_now=True)
            if next_idx_box is not None:
                next_idx_box[0] = row["index"] + 1
        else:
            if hasattr(agent, "reset"):
                agent.reset(seed=seed)
            game = FastGame(n_players=4, seed=seed)
            rewards = game.run(callables)

        if rewards[seat] == 1:
            wins += 1
    return wins


def make_agent(mode, n_players, args):
    if mode == "reactive":
        encoder = load_encoder(CKPT_DIR / "encoder.pt", device=args.device)
        policy = load_policy(CKPT_DIR / "policy.pt", device=args.device)
        sample_gate = args.threshold is None
        thresh = 0.20 if args.threshold is None else args.threshold
        return ReactiveAgent(encoder, policy, n_players=n_players, device=args.device, sample_gate=sample_gate, gate_threshold=thresh)

    weights = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0) if mode == "1step" else DEFAULT_HORIZON_WEIGHTS
    return LatentPlannerAgent.from_checkpoints(
        ckpt_dir=CKPT_DIR,
        device=args.device,
        n_players=n_players,
        n_candidates=args.candidates,
        horizon_weights=weights,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("reactive", "1step", "planner"), default="planner")
    ap.add_argument("--pool", choices=("competitors", "scripted", "all"), default="competitors")
    ap.add_argument("--opponents", default="", help="optional comma-separated custom opponent list (overrides --pool)")
    ap.add_argument("--games", type=int, default=10, help="games per 2p opponent matchup")
    ap.add_argument("--games-4p", type=int, default=8, help="4-player free-for-all games (0 to skip)")
    ap.add_argument("--candidates", type=int, default=16, help="K candidate plans for lookahead modes")
    ap.add_argument("--threshold", type=float, default=None, help="reactive mode only: hard gate threshold")
    ap.add_argument("--replays", default=str(DEFAULT_REPLAYS), help="replay_memory folder for saving benchmark games")
    ap.add_argument("--no-save-replays", action="store_true", help="do not record benchmark games into replay_memory/")
    ap.add_argument("--calibrate-elo", action="store_true", help="run bot-vs-bot round-robin to calibrate Elo anchors")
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
        )
        return

    if args.opponents:
        opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]
    elif args.pool == "competitors":
        opponents = competitor_pool()
    elif args.pool == "scripted":
        opponents = list(SCRIPTED_OPPONENTS)
    else:
        seen = set()
        opponents = [o for o in list(SCRIPTED_OPPONENTS) + competitor_pool() if not (o in seen or seen.add(o))]

    elos = load_elo_anchors()
    agent_2p = make_agent(args.mode, 2, args)
    next_idx_box = [next_replay_index(args.replays)] if save_replays else None
    start_idx = next_idx_box[0] if next_idx_box else 0

    desc = f"mode={args.mode}" + (f", K={args.candidates}" if args.mode != "reactive" else "")
    print(f"Benchmarking ({desc}, {args.games} games/bot, save_replays={save_replays}) on {args.device}:")
    print(f"  {'opponent':16s}  {'opp_elo':>7s}  {'wins':>8s}  {'win%':>6s}  {'ties':>4s}  {'avg_turns':>9s}")

    started = time.time()
    total_w = total_g = 0
    elo_results = []
    for name in opponents:
        w, l, t, avg_len = play_2p_match(
            agent_2p,
            args.mode,
            name,
            n_games=args.games,
            replay_root=args.replays,
            save_replays=save_replays,
            next_idx_box=next_idx_box,
        )
        total_w += w
        total_g += args.games
        elo_results.append((name, w, l, t))
        opp_elo_str = f"{elos[name]:7.0f}" if name in elos else "      -"
        print(f"  {name:16s}  {opp_elo_str}  {w:3d}/{args.games:<4d}  {100 * w / args.games:5.1f}%  {t:4d}  {avg_len:9.1f}", flush=True)

    print(f"  {'OVERALL 2P':16s}           {total_w:3d}/{total_g:<4d}  {100 * total_w / total_g:5.1f}%")

    if elos:
        est_elo, se = estimate_agent_elo(elo_results, elos)
        if est_elo == est_elo:  # not NaN
            print(f"  ESTIMATED ELO:    {est_elo:.1f} +/- {se:.1f}  (95% CI: [{est_elo - 1.96 * se:.0f}, {est_elo + 1.96 * se:.0f}])")
    else:
        print("  (Run `eval_bots.py --calibrate-elo` once to enable Elo estimation.)")

    if args.games_4p > 0:
        avail_comps = [c for c in ("subham_v14", "subham_v16", "lead-sniper") if c in list_competitors() or c == "lead-sniper"]
        opps_4p = tuple(avail_comps[:3]) if len(avail_comps) >= 3 else ("lead-sniper", "economist", "comet-chaser")
        agent_4p = make_agent(args.mode, 4, args)
        w4 = play_4p_match(
            agent_4p,
            args.mode,
            opponents=opps_4p,
            n_games=args.games_4p,
            replay_root=args.replays,
            save_replays=save_replays,
            next_idx_box=next_idx_box,
        )
        print(f"  4P vs {list(opps_4p)}: {w4}/{args.games_4p} ({100 * w4 / args.games_4p:5.1f}%, chance = 25.0%)")

    if save_replays and next_idx_box is not None:
        print(f"Saved {next_idx_box[0] - start_idx} benchmark games to {args.replays} (with forecasts & action targets).")
    print(f"Done in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
