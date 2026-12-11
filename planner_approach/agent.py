"""Full Brain Agent: Latent-Space Lookahead Planner wiring all 5 brain regions.

Decision loop on every turn (strictly inside representation space):
  1. Sensory Cortex (`encoder.py`, frozen): encode observation -> `(z_local, z_global)`
  2. Motor Cortex (`policy.py`, frozen): propose K diverse candidate turn plans
     (HOLD, top single-planet strikes, and full-board stochastic tactical variations)
  3. Prefrontal Cortex (`world_model.py`, frozen): dream all K candidate actions
     forward across horizons `(1, 2, 3, 5, 10, 25)` in one batched forward pass
  4. Limbic System (`critic.py`, frozen): score every imagined future `V(z_hat)`
  5. Cerebellum (`functions/targeting.py`): convert the winning candidate plan
     into exact verified `[src_id, angle, ships]` orbital intercept orders

Usage:
    agent = LatentPlannerAgent.from_checkpoints(n_players=2, device="cuda")
    moves = agent(obs)
"""

import sys
from pathlib import Path

import numpy as np
import torch

_PLANNER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PLANNER_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from critic import load_critic
from functions.features import N_SLOTS, obs_to_tokens, start_turns
from functions.sim import P_ID, P_OWNER, P_SHIPS
from functions.targeting import TargetSolver
from planner_approach.encoder import load_encoder
from planner_approach.world_model import load_world_model
from policy import FRACTIONS, load_policy

CKPT_DIR = _PLANNER_DIR / "checkpoints"

# Horizon weights for scoring imagined futures across (1, 2, 3, 5, 10, 25) turns ahead.
DEFAULT_HORIZON_WEIGHTS = (0.10, 0.10, 0.15, 0.20, 0.25, 0.20)


def _plans_to_tensors(plans, device):
    """Pack K candidate plans (lists of `(src_slot, tgt_slot, frac)`) into batched tensors."""
    K = len(plans)
    act_mask = np.zeros((K, N_SLOTS), dtype=bool)
    target_slot = np.full((K, N_SLOTS), -1, dtype=np.int64)
    launch_frac = np.zeros((K, N_SLOTS), dtype=np.float32)

    for k, plan in enumerate(plans):
        for src, tgt, frac in plan:
            act_mask[k, src] = True
            target_slot[k, src] = tgt
            launch_frac[k, src] = frac

    return (
        torch.from_numpy(act_mask).to(device),
        torch.from_numpy(target_slot).to(device),
        torch.from_numpy(launch_frac).to(device),
    )


class LatentPlannerAgent:
    """Plans inside frozen latent space using Motor Cortex proposals + World Model + Critic."""

    def __init__(
        self,
        encoder,
        policy,
        world_model,
        critic,
        n_players=2,
        n_candidates=16,
        horizon_weights=DEFAULT_HORIZON_WEIGHTS,
        temp=0.9,
        device="cpu",
        seed=0,
    ):
        self.encoder = encoder.to(device).eval()
        self.policy = policy.to(device).eval()
        self.world_model = world_model.to(device).eval()
        self.critic = critic.to(device).eval()
        self.n_players = n_players
        self.n_candidates = n_candidates
        self.temp = temp
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.turns = None

        w = torch.tensor(horizon_weights, dtype=torch.float32, device=device)
        self.horizon_weights = w / w.sum()

    @classmethod
    def from_checkpoints(cls, ckpt_dir=CKPT_DIR, device="cpu", **kwargs):
        ckpt_dir = Path(ckpt_dir)
        return cls(
            encoder=load_encoder(ckpt_dir / "encoder.pt", device=device),
            policy=load_policy(ckpt_dir / "policy.pt", device=device),
            world_model=load_world_model(ckpt_dir / "world_model.pt", device=device),
            critic=load_critic(ckpt_dir / "critic.pt", device=device),
            device=device,
            **kwargs,
        )

    def reset(self, seed=None):
        self.turns = None
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def _generate_candidates(self, z_local, z_global, pmask_t, owned_idx, pmask_np):
        """Build up to `n_candidates` distinct plans: HOLD + top single strikes + sampled plans."""
        out = self.policy(z_local, z_global, pmask_t)
        h = out["h"][0]                                                # (44, d)
        gate_probs = torch.sigmoid(out["gate_logits"][0]).cpu().numpy()  # (44,)
        ptr_logits = out["ptr_logits"][0]                              # (44, 44)
        ptr_best = ptr_logits.argmax(dim=-1).cpu().numpy()             # (44,)

        def best_frac(s, t):
            idx = self.policy.frac_head(torch.cat([h[s], h[t]], dim=-1)).argmax().item()
            return FRACTIONS[idx]

        def sample_frac(s, t):
            logits = self.policy.frac_head(torch.cat([h[s], h[t]], dim=-1)) / max(self.temp, 0.1)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            return FRACTIONS[int(self.rng.choice(len(FRACTIONS), p=probs))]

        # Always evaluate HOLD first.
        candidates = [[]]

        # Add surgical 1-planet strikes from the 3 highest-gate-probability owned planets.
        top_owned = sorted(owned_idx, key=lambda s: gate_probs[s], reverse=True)[:3]
        for s in top_owned:
            t = int(ptr_best[s])
            if pmask_np[t] and t != s:
                candidates.append([(s, t, best_frac(s, t))])

        # Add diverse full-board tactical samples across conservative, calibrated, and aggressive scales.
        scales = (0.7, 1.0, 1.0, 1.4)
        ptr_probs_cache = {}
        while len(candidates) < self.n_candidates:
            scale = scales[len(candidates) % len(scales)]
            plan = []
            for s in owned_idx:
                p = min(0.95, float(gate_probs[s]) * scale)
                if self.rng.random() < p:
                    # 50% best target, 50% sampled from top-4 targets
                    if self.rng.random() < 0.5:
                        t = int(ptr_best[s])
                    else:
                        if s not in ptr_probs_cache:
                            top_v, top_i = torch.topk(ptr_logits[s], k=min(4, int(pmask_np.sum())))
                            pr = torch.softmax(top_v / max(self.temp, 0.1), dim=-1).cpu().numpy()
                            ptr_probs_cache[s] = (top_i.cpu().numpy(), pr)
                        idxs, pr = ptr_probs_cache[s]
                        t = int(self.rng.choice(idxs, p=pr))
                    if pmask_np[t] and t != s:
                        frac = best_frac(s, t) if self.rng.random() < 0.5 else sample_frac(s, t)
                        plan.append((s, t, frac))
            candidates.append(plan)

        # Deduplicate plans while preserving order.
        unique, seen = [], set()
        for plan in candidates:
            key = tuple(plan)
            if key not in seen:
                seen.add(key)
                unique.append(plan)
        return unique

    @torch.no_grad()
    def select_plan(self, z_local, z_global, pmask_t, owned_idx, pmask_np):
        """Propose K candidates, dream them in latent space, and return the Critic's top choice."""
        candidates = self._generate_candidates(z_local, z_global, pmask_t, owned_idx, pmask_np)
        K = len(candidates)
        if K == 1:
            return candidates[0]

        act_mask, target_slot, launch_frac = _plans_to_tensors(candidates, self.device)
        z_local_k = z_local.expand(K, -1, -1)                          # (K, 44, d)
        z_global_k = z_global.expand(K, -1)                            # (K, d)

        # Prefrontal Cortex: dream all K candidates forward in one batched call.
        z_hats = self.world_model(z_local_k, z_global_k, act_mask, target_slot, launch_frac)  # (K, H, d)
        H, D = z_hats.shape[1], z_hats.shape[2]

        # Limbic System: score every imagined future state.
        vals = self.critic.score(z_hats.reshape(K * H, D)).view(K, H)  # (K, H)
        scores = (vals * self.horizon_weights.unsqueeze(0)).sum(dim=-1)  # (K,)
        best_idx = int(scores.argmax().item())
        return candidates[best_idx]

    @torch.no_grad()
    def __call__(self, obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else obs.step)
        player = int(obs["player"] if isinstance(obs, dict) else obs.player)
        planets = obs["planets"] if isinstance(obs, dict) else obs.planets
        if step == 0 or self.turns is None:
            self.turns = start_turns(planets, self.n_players)

        toks = obs_to_tokens(obs, self.n_players, turns=self.turns)
        pids = toks["pids"]                                            # (44,) int32
        pmask_np = toks["pmask"]                                       # (44,) bool
        by_id = {int(p[P_ID]): p for p in planets}

        owned_idx = [
            s for s, pid in enumerate(pids)
            if pid >= 0 and int(by_id[int(pid)][P_OWNER]) == player and by_id[int(pid)][P_SHIPS] > 0
        ]
        if not owned_idx:
            return []

        batch = {
            "planets": torch.from_numpy(toks["planets"]).unsqueeze(0).to(self.device),
            "pmask": torch.from_numpy(pmask_np).unsqueeze(0).to(self.device),
            "global": torch.from_numpy(toks["global"]).unsqueeze(0).to(self.device),
        }

        # 1. Sensory Cortex -> latent state
        z_local, z_global = self.encoder(batch)                        # (1, 44, d), (1, d)

        # 2-4. Motor Cortex + Prefrontal World Model + Limbic Critic -> best plan
        plan = self.select_plan(z_local, z_global, batch["pmask"], owned_idx, pmask_np)
        if not plan:
            return []

        # 5. Cerebellum -> exact verified orbital launch angles
        solver = TargetSolver(obs)
        moves = []
        for src_slot, tgt_slot, frac in plan:
            src_id, tgt_id = int(pids[src_slot]), int(pids[tgt_slot])
            garrison = int(by_id[src_id][P_SHIPS])
            ships = max(1, min(garrison, int(round(garrison * frac))))
            hit = solver.solve(src_id, tgt_id, ships)
            if hit is not None:
                moves.append([src_id, hit[0], ships])
        return moves
