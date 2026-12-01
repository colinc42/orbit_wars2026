"""Benchmark our agents against Orbit Wars scripted opponents via `functions/fastsim.py`.

    .venv\\Scripts\\python functions\\eval_bots.py --mode reactive --games 10
    .venv\\Scripts\\python functions\\eval_bots.py --mode planner  --games 10 --candidates 16
    .venv\\Scripts\\python functions\\eval_bots.py --mode 1step    --games 10 --candidates 16
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from agent import DEFAULT_HORIZON_WEIGHTS, LatentPlannerAgent
from encoder import load_encoder
from functions.fastsim import FastGame, as_callable
from policy import ReactiveAgent, load_policy

CKPT_DIR = ROOT / "checkpoints"

OPPONENTS_2P = (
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


def play_2p_match(agent, opponent_name, n_games=10, seed_offset=100000):
    """Play `n_games` 2-player matches (alternating seat 0 and seat 1)."""
    opp = as_callable(opponent_name)
    wins = ties = 0
    total_steps = 0
    for i in range(n_games):
        seat = i % 2
        agent.reset(seed=i)
        game = FastGame(n_players=2, seed=seed_offset + i)
        players = [agent, opp] if seat == 0 else [opp, agent]
        rewards = game.run(players)
        total_steps += game.step_count
        if rewards[seat] == 1 and rewards[1 - seat] == 1:
            ties += 1
        elif rewards[seat] == 1:
            wins += 1
    return wins, ties, total_steps / max(n_games, 1)


def play_4p_match(agent, opponents=("lead-sniper", "economist", "comet-chaser"), n_games=12, seed_offset=200000):
    """Play `n_games` 4-player matches rotating through all 4 seats."""
    opps = [as_callable(name) for name in opponents]
    wins = 0
    for i in range(n_games):
        seat = i % 4
        agent.reset(seed=i)
        game = FastGame(n_players=4, seed=seed_offset + i)
        players = opps[:seat] + [agent] + opps[seat:]
        rewards = game.run(players)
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
    ap.add_argument("--games", type=int, default=10, help="games per 2p opponent matchup")
    ap.add_argument("--games-4p", type=int, default=12, help="4-player free-for-all games")
    ap.add_argument("--candidates", type=int, default=16, help="K candidate plans for lookahead modes")
    ap.add_argument("--threshold", type=float, default=None, help="reactive mode only: hard gate threshold")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    agent_2p = make_agent(args.mode, 2, args)
    desc = f"mode={args.mode}" + (f", K={args.candidates}" if args.mode != "reactive" else "")
    print(f"Benchmarking ({desc}, {args.games} games/bot) on {args.device}:")
    print(f"  {'opponent':16s}  {'wins':>8s}  {'win%':>6s}  {'ties':>4s}  {'avg_turns':>9s}")

    started = time.time()
    total_w = total_g = 0
    for name in OPPONENTS_2P:
        w, t, avg_len = play_2p_match(agent_2p, name, n_games=args.games)
        total_w += w
        total_g += args.games
        print(f"  {name:16s}  {w:3d}/{args.games:<4d}  {100 * w / args.games:5.1f}%  {t:4d}  {avg_len:9.1f}", flush=True)

    print(f"  {'OVERALL 2P':16s}  {total_w:3d}/{total_g:<4d}  {100 * total_w / total_g:5.1f}%")

    if args.games_4p > 0:
        agent_4p = make_agent(args.mode, 4, args)
        w4 = play_4p_match(agent_4p, n_games=args.games_4p)
        print(f"  {'4P (top bots)':16s}  {w4:3d}/{args.games_4p:<4d}  {100 * w4 / args.games_4p:5.1f}%  (chance = 25.0%)")
    print(f"Done in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
