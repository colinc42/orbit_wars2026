"""Benchmark a trained agent against Orbit Wars scripted opponents via `fastsim.py`.

    .venv\\Scripts\\python eval_bots.py --games 20
    .venv\\Scripts\\python eval_bots.py --games 40 --threshold 0.40
"""

import argparse
import time
from pathlib import Path

import torch

from encoder import load_encoder
from fastsim import FastGame, as_callable
from policy import ReactiveAgent, load_policy

ROOT = Path(__file__).resolve().parent
DEFAULT_ENCODER = ROOT / "checkpoints" / "encoder.pt"
DEFAULT_POLICY = ROOT / "checkpoints" / "policy.pt"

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


def play_2p_match(agent, opponent_name, n_games=20, seed_offset=100000):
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


def play_4p_match(agent, opponents=("lead-sniper", "economist", "comet-chaser"), n_games=20, seed_offset=200000):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default=str(DEFAULT_ENCODER))
    ap.add_argument("--policy", default=str(DEFAULT_POLICY))
    ap.add_argument("--games", type=int, default=20, help="games per opponent matchup")
    ap.add_argument("--threshold", type=float, default=None, help="if set, use hard threshold instead of Bernoulli gate sampling")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    encoder = load_encoder(args.encoder, device=args.device)
    policy = load_policy(args.policy, device=args.device)

    sample_gate = args.threshold is None
    thresh = 0.20 if args.threshold is None else args.threshold
    mode = "Bernoulli gate sampling" if sample_gate else f"gate_threshold={thresh}"
    agent_2p = ReactiveAgent(encoder, policy, n_players=2, device=args.device, sample_gate=sample_gate, gate_threshold=thresh)
    print(f"Benchmarking ReactiveAgent ({mode}, {args.games} games/bot) on {args.device}:")
    print(f"  {'opponent':16s}  {'wins':>8s}  {'win%':>6s}  {'ties':>4s}  {'avg_turns':>9s}")

    started = time.time()
    total_w = total_g = 0
    for name in OPPONENTS_2P:
        w, t, avg_len = play_2p_match(agent_2p, name, n_games=args.games)
        total_w += w
        total_g += args.games
        print(f"  {name:16s}  {w:3d}/{args.games:<4d}  {100 * w / args.games:5.1f}%  {t:4d}  {avg_len:9.1f}", flush=True)

    print(f"  {'OVERALL 2P':16s}  {total_w:3d}/{total_g:<4d}  {100 * total_w / total_g:5.1f}%")

    agent_4p = ReactiveAgent(encoder, policy, n_players=4, device=args.device, sample_gate=sample_gate, gate_threshold=thresh)
    w4 = play_4p_match(agent_4p, n_games=args.games)
    print(f"  {'4P (top bots)':16s}  {w4:3d}/{args.games:<4d}  {100 * w4 / args.games:5.1f}%  (chance = 25.0%)")
    print(f"Done in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
