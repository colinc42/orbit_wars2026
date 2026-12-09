"""Streaming LGN-V1 Graph Agent (Reactive & Latent-Space Lookahead) + Benchmark CLI.

Connects all five brain-inspired modules into a Kaggle-compatible Orbit Wars agent:
  1. Sensory Cortex:     `LGNV1GraphEncoder` (`graph_encoder.py`) maintaining closed-loop
                         temporal state `(H^(t-1), pids)` across turns
  2. Motor Cortex:       `ActionProposer` (reused from root `policy.py`) proposing K candidate plans
  3. Prefrontal Cortex:  `LatentWorldModel` (`world_model.py`) imagining each candidate's rollout
  4. Limbic Valuation:   `Critic` (reused from root `critic.py`) scoring imagined trajectories
  5. Cerebellum:         `TargetSolver` (reused from root `targeting.py`) solving exact intercept angles

If `world_model` or `critic` is omitted (or `--mode reactive`), runs directly
from `LGNV1GraphEncoder -> ActionProposer -> TargetSolver`.

Benchmark against scripted bots (reusing `eval_bots.py`):
    .venv\\Scripts\\python graph_approach/agent.py --mode reactive --games 20
    .venv\\Scripts\\python graph_approach/agent.py --mode lookahead --candidates 8 --horizon 3 --games 20
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

_GRAPH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _GRAPH_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from critic import load_critic
from functions.eval_bots import SCRIPTED_OPPONENTS, play_2p_match, play_4p_match
from functions.features import obs_to_tokens, start_turns
from graph_approach.graph_encoder import load_graph_encoder
from graph_approach.world_model import load_world_model
from policy import FRACTIONS, load_policy
from functions.sim import P_ID, P_OWNER, P_SHIPS
from functions.targeting import TargetSolver

CKPT_DIR = _GRAPH_DIR / "checkpoints"


def _dedupe_plans(plans):
    """Deduplicate candidate plans while preserving their order."""
    seen = set()
    unique = []
    for plan in plans:
        key = tuple(sorted((int(s), int(t), round(float(f), 3)) for s, t, f in plan))
        if key not in seen:
            seen.add(key)
            unique.append(plan)
    return unique


class GraphAgent:
    """Kaggle-compatible streaming agent using `LGNV1GraphEncoder` + optional latent lookahead."""

    def __init__(
        self,
        encoder,
        policy,
        world_model=None,
        critic=None,
        n_players=2,
        device="cpu",
        sample_gate=True,
        gate_threshold=0.20,
        num_candidates=8,
        plan_horizon=3,
        horizon_discount=0.95,
        propose_temp=1.0,
        rollout_policy=False,
        seed=0,
    ):
        self.encoder = encoder.to(device).eval()
        self.policy = policy.to(device).eval()
        self.world_model = world_model.to(device).eval() if world_model is not None else None
        self.critic = critic.to(device).eval() if critic is not None else None

        self.n_players = n_players
        self.device = device
        self.sample_gate = sample_gate
        self.gate_threshold = gate_threshold
        self.num_candidates = int(num_candidates)
        self.plan_horizon = int(plan_horizon)
        self.horizon_discount = float(horizon_discount)
        self.propose_temp = float(propose_temp)
        self.rollout_policy = bool(rollout_policy)

        self.rng = np.random.default_rng(seed)
        self.turns = None
        self.prev_state = None
        self.last_aux = None

    @classmethod
    def from_checkpoints(
        cls,
        ckpt_dir=CKPT_DIR,
        device="cpu",
        n_players=2,
        lookahead=True,
        sample_gate=True,
        gate_threshold=0.20,
        num_candidates=16,
        plan_horizon=3,
        horizon_discount=0.95,
        propose_temp=1.0,
        rollout_policy=False,
        seed=0,
    ):
        """Load trained LGN-V1 checkpoints from `ckpt_dir` into a ready-to-run `GraphAgent`."""
        ckpt_dir = Path(ckpt_dir)
        encoder = load_graph_encoder(ckpt_dir / "graph_encoder.pt", device=device)
        policy = load_policy(ckpt_dir / "policy.pt", device=device)
        world_model = load_world_model(ckpt_dir / "world_model.pt", device=device) if lookahead else None
        critic = load_critic(ckpt_dir / "critic.pt", device=device) if lookahead else None
        return cls(
            encoder=encoder,
            policy=policy,
            world_model=world_model,
            critic=critic,
            n_players=n_players,
            device=device,
            sample_gate=sample_gate,
            gate_threshold=gate_threshold,
            num_candidates=num_candidates,
            plan_horizon=plan_horizon,
            horizon_discount=horizon_discount,
            propose_temp=propose_temp,
            rollout_policy=rollout_policy,
            seed=seed,
        )

    @property
    def uses_lookahead(self):
        return self.world_model is not None and self.critic is not None

    def reset(self, seed=None):
        """Clear episode-specific rotation and closed-loop LGN-V1 temporal state."""
        self.turns = None
        self.prev_state = None
        self.last_aux = None
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def _select_reactive_plan(self, z_local, z_global, pmask_t, owned_mask, pmask_np):
        """Fast reactive plan from `ActionProposer` without world-model rollouts."""
        out = self.policy(z_local, z_global, pmask_t)
        gate_probs = torch.sigmoid(out["gate_logits"][0]).cpu().numpy()            # (44,)
        ptr_best = out["ptr_logits"][0].argmax(dim=-1).cpu().numpy()               # (44,)
        h = out["h"][0]                                                            # (44, d)

        plan = []
        for src_slot in np.flatnonzero(owned_mask):
            fire = (
                (self.rng.random() < gate_probs[src_slot])
                if self.sample_gate
                else (gate_probs[src_slot] >= self.gate_threshold)
            )
            if not fire:
                continue
            tgt_slot = int(ptr_best[src_slot])
            if not pmask_np[tgt_slot] or tgt_slot == src_slot:
                continue
            fbin = int(self.policy.frac_head(torch.cat([h[src_slot], h[tgt_slot]], dim=-1)).argmax().item())
            plan.append((int(src_slot), tgt_slot, FRACTIONS[fbin]))
        return plan

    def _select_lookahead_plan(self, z_local, z_global, pmask_t, owned_t):
        """Propose K candidate plans, dream each in latent space, and pick the highest Critic value."""
        raw_plans = self.policy.propose(
            z_local,
            z_global,
            pmask_t,
            owned_t,
            k=self.num_candidates,
            gate_threshold=self.gate_threshold,
            temp=self.propose_temp,
        )
        plans = _dedupe_plans(raw_plans)
        if len(plans) == 1:
            return plans[0]

        z_g_traj, _ = self.world_model.imagine(
            z_local,
            z_global,
            pmask_t,
            plans,
            horizon=self.plan_horizon,
            continuation_policy=self.policy if self.rollout_policy else None,
            owned_mask=owned_t if self.rollout_policy else None,
            gate_threshold=self.gate_threshold,
        )                                                                          # (U, H, d)

        U, H, D = z_g_traj.shape
        values = self.critic.score(z_g_traj.reshape(U * H, D)).view(U, H)          # (U, H)
        weights = torch.tensor(
            [self.horizon_discount ** i for i in range(H)],
            device=values.device,
            dtype=values.dtype,
        )                                                                          # (H,)
        weights = weights / weights.sum()
        plan_scores = (values * weights.unsqueeze(0)).sum(dim=-1)                  # (U,)
        return plans[int(plan_scores.argmax().item())]

    @torch.no_grad()
    def __call__(self, obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else obs.step)
        player = int(obs["player"] if isinstance(obs, dict) else obs.player)
        planets = obs["planets"] if isinstance(obs, dict) else obs.planets
        if step == 0 or self.turns is None:
            self.turns = start_turns(planets, self.n_players)
            self.prev_state = None

        toks = obs_to_tokens(obs, self.n_players, turns=self.turns)
        pids = toks["pids"]                                                        # (44,) int32
        pmask_np = toks["pmask"]                                                   # (44,) bool
        by_id = {int(p[P_ID]): p for p in planets}

        owned_mask = np.zeros(len(pids), dtype=bool)
        for s, pid in enumerate(pids):
            if pid >= 0:
                p = by_id[int(pid)]
                if int(p[P_OWNER]) == player and p[P_SHIPS] > 0:
                    owned_mask[s] = True

        batch = {
            "planets": torch.from_numpy(toks["planets"]).unsqueeze(0).to(self.device),
            "pmask": torch.from_numpy(pmask_np).unsqueeze(0).to(self.device),
            "pids": torch.from_numpy(pids).unsqueeze(0).to(self.device),
            "global": torch.from_numpy(toks["global"]).unsqueeze(0).to(self.device),
        }

        # Always advance the closed-loop thalamocortical state even if we hold this turn.
        z_local, z_global, self.prev_state, self.last_aux = self.encoder.step(batch, prev_state=self.prev_state)
        if not owned_mask.any():
            return []

        if self.uses_lookahead:
            owned_t = torch.from_numpy(owned_mask).unsqueeze(0).to(self.device)    # (1, 44)
            plan = self._select_lookahead_plan(z_local, z_global, batch["pmask"], owned_t)
        else:
            plan = self._select_reactive_plan(z_local, z_global, batch["pmask"], owned_mask, pmask_np)

        if not plan:
            return []

        solver = TargetSolver(obs)
        moves = []
        for src_slot, tgt_slot, frac in plan:
            if not owned_mask[src_slot] or not pmask_np[tgt_slot] or src_slot == tgt_slot:
                continue
            src_id, tgt_id = int(pids[src_slot]), int(pids[tgt_slot])
            garrison = int(by_id[src_id][P_SHIPS])
            ships = max(1, min(garrison, int(round(garrison * frac))))
            hit = solver.solve(src_id, tgt_id, ships)
            if hit is not None:
                moves.append([src_id, hit[0], ships])
        return moves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default=str(CKPT_DIR / "graph_encoder.pt"))
    ap.add_argument("--policy", default=str(CKPT_DIR / "policy.pt"))
    ap.add_argument("--world-model", default=str(CKPT_DIR / "world_model.pt"))
    ap.add_argument("--critic", default=str(CKPT_DIR / "critic.pt"))
    ap.add_argument("--mode", choices=("auto", "reactive", "lookahead"), default="auto")
    ap.add_argument("--games", type=int, default=20, help="games per opponent matchup")
    ap.add_argument("--candidates", type=int, default=8, help="K candidate plans for lookahead")
    ap.add_argument("--horizon", type=int, default=3, help="imagined rollout depth in turns")
    ap.add_argument("--threshold", type=float, default=None, help="hard launch threshold (else Bernoulli in reactive)")
    ap.add_argument("--rollout-policy", action="store_true", help="use greedy policy continuation during multi-step dreams")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    encoder = load_graph_encoder(args.encoder, device=args.device)
    policy = load_policy(args.policy, device=args.device)

    want_lookahead = args.mode == "lookahead" or (
        args.mode == "auto" and Path(args.world_model).exists() and Path(args.critic).exists()
    )
    world_model = load_world_model(args.world_model, device=args.device) if want_lookahead else None
    critic = load_critic(args.critic, device=args.device) if want_lookahead else None

    sample_gate = args.threshold is None
    thresh = 0.20 if args.threshold is None else args.threshold
    desc = (
        f"lookahead K={args.candidates} H={args.horizon}"
        if want_lookahead
        else ("reactive (Bernoulli)" if sample_gate else f"reactive (threshold={thresh})")
    )

    common_kwargs = dict(
        encoder=encoder,
        policy=policy,
        world_model=world_model,
        critic=critic,
        device=args.device,
        sample_gate=sample_gate,
        gate_threshold=thresh,
        num_candidates=args.candidates,
        plan_horizon=args.horizon,
        rollout_policy=args.rollout_policy,
    )
    agent_2p = GraphAgent(n_players=2, **common_kwargs)
    print(f"Benchmarking GraphAgent [{desc}, {args.games} games/bot] on {args.device}:")
    print(f"  {'opponent':16s}  {'wins':>8s}  {'win%':>6s}  {'ties':>4s}  {'avg_turns':>9s}")

    started = time.time()
    total_w = total_g = 0
    label = "graph_planner" if want_lookahead else "graph_reactive"
    for name in SCRIPTED_OPPONENTS:
        w, _, t, avg_len = play_2p_match(agent_2p, label, name, n_games=args.games, save_replays=False)
        total_w += w
        total_g += args.games
        print(f"  {name:16s}  {w:3d}/{args.games:<4d}  {100 * w / args.games:5.1f}%  {t:4d}  {avg_len:9.1f}", flush=True)

    print(f"  {'OVERALL 2P':16s}  {total_w:3d}/{total_g:<4d}  {100 * total_w / total_g:5.1f}%")

    agent_4p = GraphAgent(n_players=4, **common_kwargs)
    w4 = play_4p_match(agent_4p, label, n_games=args.games, save_replays=False)
    print(f"  {'4P (top bots)':16s}  {w4:3d}/{args.games:<4d}  {100 * w4 / args.games:5.1f}%  (chance = 25.0%)")
    print(f"Done in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
