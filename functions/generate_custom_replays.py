"""Generate custom replay memories from any selection of opponents (including self-play).

Supports our trained neural models (`planner`, `1step`, `reactive`), downloaded Kaggle
competitors (`subham_v14`, `subham_v16`, `subham_v18`, `neekhil_v2`, `kvatsa5`), any
`.py` Kaggle submission, and built-in/scripted bots (`lead-sniper`, `economist`, ...).

Examples:
  # 50 games of planner self-play (2-player):
  .venv\\Scripts\\python functions\\generate_custom_replays.py --games 50 --opponents planner,planner

  # 100 games of planner sparring against strong Kaggle competitors:
  .venv\\Scripts\\python functions\\generate_custom_replays.py --games 100 --opponents planner --pool subham_v14,subham_v16,neekhil_v2

  # 40 four-player games drawn from a custom pool:
  .venv\\Scripts\\python functions\\generate_custom_replays.py --games 40 --players 4 --pool planner,subham_v14,subham_v16,lead-sniper

  # Pure CPU bot-vs-bot generation in parallel across 6 workers:
  .venv\\Scripts\\python functions\\generate_custom_replays.py --games 100 --pool subham_v14,subham_v16,kvatsa5,lead-sniper --workers 6
"""

import argparse
import random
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
from functions.fastsim import as_callable
from functions.replay import append_replay, next_replay_index, play_and_record
from policy import ReactiveAgent, load_policy

CKPT_DIR = ROOT / "checkpoints"
DEFAULT_REPLAYS = ROOT / "replay_memory"
NEURAL_SPECS = {"planner", "1step", "reactive"}


def build_agent(spec, n_players, device="cpu", candidates=16, ckpt_dir=CKPT_DIR, cache=None):
    """Resolve any neural spec (`planner`, `1step`, `reactive`) or bot/competitor spec."""
    if spec not in NEURAL_SPECS:
        return as_callable(spec)

    # Share read-only frozen neural weights across seats (important for self-play!)
    cache = cache if cache is not None else {}
    if "encoder" not in cache:
        cache["encoder"] = load_encoder(ckpt_dir / "encoder.pt", device=device)
    if "policy" not in cache:
        cache["policy"] = load_policy(ckpt_dir / "policy.pt", device=device)

    if spec == "reactive":
        return ReactiveAgent(cache["encoder"], cache["policy"], n_players=n_players, device=device, sample_gate=True)

    if "world_model" not in cache:
        from world_model import load_world_model
        cache["world_model"] = load_world_model(ckpt_dir / "world_model.pt", device=device)
    if "critic" not in cache:
        from critic import load_critic
        cache["critic"] = load_critic(ckpt_dir / "critic.pt", device=device)

    weights = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0) if spec == "1step" else DEFAULT_HORIZON_WEIGHTS
    return LatentPlannerAgent(
        encoder=cache["encoder"],
        policy=cache["policy"],
        world_model=cache["world_model"],
        critic=cache["critic"],
        n_players=n_players,
        n_candidates=candidates,
        horizon_weights=weights,
        device=device,
    )


def plan_matchups(n_games, n_players, opponents, pool, seed):
    """Build a list of `n_games` player-name tuples, rotating seats evenly."""
    rng = random.Random(f"custom-matchups-{seed}")
    matchups = []
    for i in range(n_games):
        if opponents and len(opponents) == n_players:
            # Fixed lineup (e.g. planner,planner or planner,subham_v16): rotate seats every game.
            shift = i % n_players
            seats = opponents[shift:] + opponents[:shift]
        elif opponents and pool:
            # Fixed hero(es) plus opponents sampled from pool (cycled cleanly when 2p).
            need = n_players - len(opponents)
            if need == 1:
                chosen = [pool[i % len(pool)]]
            else:
                chosen = rng.choices(pool, k=need)
            seats = list(opponents) + chosen
            shift = i % n_players
            seats = seats[shift:] + seats[:shift]
        elif pool:
            seats = rng.sample(pool, k=n_players) if len(pool) >= n_players and i % 4 != 0 else rng.choices(pool, k=n_players)
        else:
            raise ValueError("Provide --opponents (length == --players), --pool, or both.")
        matchups.append(tuple(seats))
    return matchups


def _run_cpu_worker(job):
    """Worker function for parallel bot-vs-bot replay generation (no neural GPU agents)."""
    seats, game_seed, noise_rate, start_mode, source = job
    callables = [as_callable(s) for s in seats]
    noise = [noise_rate] * len(seats)
    arrays, meta, rewards, steps = play_and_record(seats, callables, game_seed, noise=noise, start=start_mode, source=source)
    return arrays, meta, rewards, steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=20, help="number of games to generate")
    ap.add_argument("--players", type=int, choices=(2, 4), default=2, help="players per game (2 or 4)")
    ap.add_argument("--opponents", default="", help="comma-separated fixed seats (e.g. 'planner,planner' or 'planner')")
    ap.add_argument("--pool", default="", help="comma-separated opponent pool to fill remaining seats")
    ap.add_argument("--noise", type=float, default=0.0, help="optional action mistake rate (0.0 = clean)")
    ap.add_argument("--scrambled-prob", type=float, default=0.0, help="fraction of games using scrambled mid-game starts")
    ap.add_argument("--candidates", type=int, default=16, help="K candidate plans for planner/1step")
    ap.add_argument("--out", default=str(DEFAULT_REPLAYS), help="replay_memory root folder")
    ap.add_argument("--source", default="custom", help="tag stored in index.jsonl['source']")
    ap.add_argument("--seed", type=int, default=500000, help="starting map seed")
    ap.add_argument("--max-gb", type=float, default=1.0, help="stop if added .npz files exceed this many GB")
    ap.add_argument("--workers", type=int, default=1, help="CPU workers (auto-forced to 1 when using GPU neural agents)")
    ap.add_argument("--no-precompute", action="store_true", help="skip per-game forecast & action_target precomputation")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]
    pool = [s.strip() for s in args.pool.split(",") if s.strip()]
    if opponents and not pool and len(opponents) != args.players:
        if len(opponents) == 1:
            opponents = opponents * args.players  # convenience: --opponents planner => self-play!
        else:
            ap.error(f"--opponents has {len(opponents)} entries but --players is {args.players} (pass --pool to fill)")

    matchups = plan_matchups(args.games, args.players, opponents, pool, args.seed)
    uses_neural = any(s in NEURAL_SPECS for m in matchups for s in m)
    workers = 1 if uses_neural else max(1, args.workers)
    source = "self_play" if (args.source == "custom" and len({s for m in matchups for s in m}) == 1) else args.source

    out_root = Path(args.out)
    next_idx = next_replay_index(out_root)
    budget_bytes = int(args.max_gb * 1024**3)
    added_bytes = 0
    rng = random.Random(f"start-{args.seed}")
    started = time.time()

    print(
        f"Generating {args.games} {args.players}p games (source={source}, start_index={next_idx}, "
        f"workers={workers}, device={args.device}) -> {out_root}",
        flush=True,
    )

    wins_by_agent = {}
    if workers > 1:
        jobs = [
            (
                seats,
                args.seed + i,
                args.noise,
                "scrambled" if rng.random() < args.scrambled_prob else "standard",
                source,
            )
            for i, seats in enumerate(matchups)
        ]
        with ProcessPoolExecutor(workers) as ex:
            futures = [ex.submit(_run_cpu_worker, j) for j in jobs]
            for done_i, fut in enumerate(as_completed(futures), start=1):
                arrays, meta, rewards, steps = fut.result()
                row = append_replay(out_root, arrays, index=next_idx, precompute_now=not args.no_precompute)
                next_idx += 1
                added_bytes += row["bytes"]
                if row["winner"] >= 0:
                    wname = row["agents"][row["winner"]]
                    wins_by_agent[wname] = wins_by_agent.get(wname, 0) + 1
                if done_i % 5 == 0 or done_i == args.games:
                    print(
                        f"  [{done_i:4d}/{args.games}] idx={row['index']}  {row['agents']}  "
                        f"steps={steps}  +{added_bytes/1024**2:.1f} MB  ({time.time()-started:.1f}s)",
                        flush=True,
                    )
                if added_bytes >= budget_bytes:
                    print(f"Reached --max-gb {args.max_gb} GB limit; stopping.")
                    break
    else:
        cache = {}
        for i, seats in enumerate(matchups, start=1):
            callables = [
                build_agent(s, args.players, device=args.device, candidates=args.candidates, cache=cache)
                for s in seats
            ]
            start_mode = "scrambled" if rng.random() < args.scrambled_prob else "standard"
            arrays, meta, rewards, steps = play_and_record(
                seats, callables, args.seed + i - 1, noise=[args.noise] * args.players, start=start_mode, source=source
            )
            row = append_replay(out_root, arrays, index=next_idx, precompute_now=not args.no_precompute)
            next_idx += 1
            added_bytes += row["bytes"]
            if row["winner"] >= 0:
                wname = row["agents"][row["winner"]]
                wins_by_agent[wname] = wins_by_agent.get(wname, 0) + 1
            print(
                f"  [{i:4d}/{args.games}] idx={row['index']}  {list(seats)} -> winner={row['winner']} "
                f"({steps} turns, +{added_bytes/1024**2:.1f} MB, {time.time()-started:.1f}s)",
                flush=True,
            )
            if added_bytes >= budget_bytes:
                print(f"Reached --max-gb {args.max_gb} GB limit; stopping.")
                break

    print(f"Done in {time.time() - started:.1f}s. Added {added_bytes / 1024**2:.1f} MB. Wins: {wins_by_agent}")


if __name__ == "__main__":
    main()
