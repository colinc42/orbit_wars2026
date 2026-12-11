"""Real-Time Learning Brain (`RTLBrain`), Live Agent (`RTLAgent`), and
Reconsolidating Episodic Memory Bank (`EpisodicMemoryBank`).

Wires the full 256-dim self-referential architecture together:
  1. Frozen Sensory Cortex:      `SensoryEncoder` (`d_local=32, d_global=64`)
  2. Plastic Working Memory:     `MemoryCompressor` (`M=6` queries -> `z_dream (256)`)
                                 + `DreamDecoder` + 4-axis linear `ConceptAxes`
  3. Action Representation:      `ActionEncoder` (`z_local + plan -> a (64)`)
  4. Prefrontal Imagination:     `SelfRefWorldModel` (2-layer LSTM over `(1,2,4,8,16,32)`
                                 predicting both `z_hat (256)` and own next action `a_hat (64)`)
  5. Motor Cortex:               `RTLActionProposer` (fresh + carried-over `a_hat_1` plans)
  6. Sequence Dual Critics:      `PowerCritic` (trajectory power) + `ConfidenceCritic`
                                 (trajectory dream trustworthiness) -> risk-aware selection
  7. Cerebellum:                 `TargetSolver` (exact verified orbital launch angles)
  8. Episodic Memory Bank:       Exact global top-K + stochastic near-neighbor + rehearsal
                                 retrieval, reconsolidation-on-recall, prototype merging,
                                 smart sleep sweeps, and synaptic pruning.
"""

from collections import OrderedDict
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.dataset import _load_game_bundle, collate
from functions.features import N_SLOTS, global_token, obs_to_tokens, planet_tokens, start_turns
from functions.sim import MAX_SHIP_SPEED, P_ID, P_OWNER, P_PROD, P_RADIUS, P_SHIPS, P_X, P_Y, make_state
from functions.targeting import TargetSolver
from policy import FRACTIONS
from LSTM_World_Model import (
    D_ACTION,
    RTL_HORIZONS,
    ActionEncoder,
    SelfRefWorldModel,
    make_anchor_sample,
)
from rtl_encoder import (
    ATTN_TEMP,
    D_DREAM,
    D_GLOBAL,
    D_LOCAL,
    D_SLOT,
    N_QUERIES,
    ConceptAxes,
    DreamDecoder,
    MemoryCompressor,
    SensoryEncoder,
    load_sensory_encoder,
)
from rtl_modules import (
    ConfidenceCritic,
    PowerCritic,
    RTLActionProposer,
    select_candidate,
)

DEFAULT_SENSORY_CKPT = ROOT / "checkpoints" / "rtl_sensory.pt"
DEFAULT_BOOTSTRAP_CKPT = ROOT / "checkpoints" / "rtl_bootstrap.pt"
DEFAULT_LIFE_CKPT = ROOT / "checkpoints" / "rtl_agent.pt"


# =============================================================================
# 1. Unified Cognitive Stack (`RTLBrain`)
# =============================================================================

class RTLBrain(nn.Module):
    """Holds frozen `SensoryEncoder` + all 8 plastic RTL cognitive modules."""

    PLASTIC_NAMES = (
        "compressor",
        "decoder",
        "concept_axes",
        "action_encoder",
        "world_model",
        "proposer",
        "power_critic",
        "confidence_critic",
    )

    def __init__(
        self,
        sensory,
        compressor,
        decoder,
        concept_axes,
        action_encoder,
        world_model,
        proposer,
        power_critic,
        confidence_critic,
        sensory_path=str(DEFAULT_SENSORY_CKPT),
    ):
        super().__init__()
        self.sensory = sensory
        for p in self.sensory.parameters():
            p.requires_grad_(False)
        self.sensory.eval()

        self.compressor = compressor
        self.decoder = decoder
        self.concept_axes = concept_axes
        self.action_encoder = action_encoder
        self.world_model = world_model
        self.proposer = proposer
        self.power_critic = power_critic
        self.confidence_critic = confidence_critic
        self.sensory_path = str(sensory_path)

    def plastic_modules(self):
        return {name: getattr(self, name) for name in self.PLASTIC_NAMES}

    def set_plastic_train(self, mode=True):
        """Toggle plastic modules train/eval while ALWAYS keeping frozen `sensory` in eval()."""
        self.sensory.eval()
        for name in self.PLASTIC_NAMES:
            getattr(self, name).train(mode)

    def pack_state(self):
        """Serialize all configs and plastic state_dicts into one portable checkpoint dict."""
        out = {
            "sensory_path": self.sensory_path,
            "sensory_config": self.sensory.config,
        }
        for name in self.PLASTIC_NAMES:
            mod = getattr(self, name)
            out[f"{name}_config"] = mod.config
            out[name] = mod.state_dict()
        return out

    @classmethod
    def create_custom(
        cls,
        sensory,
        sensory_path=str(DEFAULT_SENSORY_CKPT),
        d_dream=D_DREAM,
        n_queries=N_QUERIES,
        d_slot=D_SLOT,
        attn_temp=ATTN_TEMP,
        device="cpu",
    ):
        """Instantiate a brand-new `RTLBrain` with custom architecture widths on top of a frozen `SensoryEncoder`."""
        sensory = sensory.to(device).eval()
        dl, dg = int(sensory.d_local), int(sensory.d_global)
        d_dream = max(int(d_dream), dg + 16)
        n_queries = max(1, int(n_queries))
        d_slot = max(8, int(d_slot))

        comp = MemoryCompressor(dl, dg, n_queries=n_queries, d_slot=d_slot, d_dream=d_dream, attn_temp=attn_temp).to(device)
        dec = DreamDecoder(d_dream, dg, n_queries=n_queries).to(device)
        axes = ConceptAxes(d_dream, dg).to(device)
        act_enc = ActionEncoder(dl, D_ACTION).to(device)
        wm = SelfRefWorldModel(d_dream, dg, D_ACTION, horizons=RTL_HORIZONS).to(device)
        prop = RTLActionProposer(dl, d_dream, D_ACTION).to(device)
        pc = PowerCritic(d_dream).to(device)
        cc = ConfidenceCritic(d_dream, D_ACTION).to(device)

        brain = cls(
            sensory=sensory,
            compressor=comp,
            decoder=dec,
            concept_axes=axes,
            action_encoder=act_enc,
            world_model=wm,
            proposer=prop,
            power_critic=pc,
            confidence_critic=cc,
            sensory_path=str(sensory_path),
        )
        brain.set_plastic_train(False)
        return brain

    @classmethod
    def from_checkpoint(cls, ckpt_path=DEFAULT_BOOTSTRAP_CKPT, sensory_path=None, device="cpu"):
        """Load `RTLBrain` from either `rtl_bootstrap.pt` or a rolling `realtime.py` checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        # Rolling life checkpoints nest brain weights under `ckpt["brain"]`.
        blob = ckpt["brain"] if "brain" in ckpt else ckpt

        s_path = Path(sensory_path or blob.get("sensory_path", DEFAULT_SENSORY_CKPT))
        if not s_path.exists():
            cand = ROOT / "checkpoints" / s_path.name
            s_path = cand if cand.exists() else DEFAULT_SENSORY_CKPT
        sensory = load_sensory_encoder(s_path, device=device)

        comp = MemoryCompressor(**blob["compressor_config"]).to(device)
        dec = DreamDecoder(**blob["decoder_config"]).to(device)
        axes = ConceptAxes(**blob["concept_axes_config"]).to(device)
        act_enc = ActionEncoder(**blob["action_encoder_config"]).to(device)
        wm = SelfRefWorldModel(**blob["world_model_config"]).to(device)
        prop = RTLActionProposer(**blob["proposer_config"]).to(device)
        pc = PowerCritic(**blob["power_critic_config"]).to(device)
        cc = ConfidenceCritic(**blob["confidence_critic_config"]).to(device)

        for name, mod in (
            ("compressor", comp),
            ("decoder", dec),
            ("concept_axes", axes),
            ("action_encoder", act_enc),
            ("world_model", wm),
            ("proposer", prop),
            ("power_critic", pc),
            ("confidence_critic", cc),
        ):
            mod.load_state_dict(blob[name])

        brain = cls(
            sensory=sensory,
            compressor=comp,
            decoder=dec,
            concept_axes=axes,
            action_encoder=act_enc,
            world_model=wm,
            proposer=prop,
            power_critic=pc,
            confidence_critic=cc,
            sensory_path=str(s_path),
        )
        brain.set_plastic_train(False)
        return brain

    @torch.no_grad()
    def snapshot_anchor(self):
        """Return a detached copy of all plastic parameters for two-speed elastic anchoring."""
        return {
            name: [p.detach().clone() for p in getattr(self, name).parameters()]
            for name in self.PLASTIC_NAMES
        }

    def anchor_penalty(self, anchor):
        """Soft L2 spring pull `mean((p - p_slow)^2)` preventing high-LR catastrophic drift."""
        if anchor is None:
            return next(self.compressor.parameters()).sum() * 0.0
        terms = []
        for name in self.PLASTIC_NAMES:
            for p, p0 in zip(getattr(self, name).parameters(), anchor[name]):
                if p.requires_grad:
                    terms.append((p - p0).pow(2).mean())
        return torch.stack(terms).mean() if terms else next(self.compressor.parameters()).sum() * 0.0

    @torch.no_grad()
    def consolidate_anchor(self, anchor, ema_decay=0.97):
        """Slowly pull neocortical anchor weights toward post-sleep plastic weights."""
        if anchor is None:
            return
        for name in self.PLASTIC_NAMES:
            for p, p0 in zip(getattr(self, name).parameters(), anchor[name]):
                p0.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)


# =============================================================================
# 1b. Subcortical Reflexive Opportunity Proposals (Evaluated in Latent Space!)
# =============================================================================

def _ceil_fraction_bin(needed, garrison, max_frac=0.85):
    """Smallest discrete fraction bin in `FRACTIONS` covering `needed`, or None if unaffordable."""
    if garrison <= 0 or needed <= 0:
        return None
    req = float(needed) / float(garrison)
    if req > max_frac:
        return None
    for f in FRACTIONS:
        if f >= req:
            return float(f)
    return float(FRACTIONS[-1]) if req <= 0.95 else None


def propose_reflex_plans(obs, pids, owned_idx):
    """Generate up to 2 subcortical reflexive opportunity plans for the Prefrontal Cortex to dream.

    NEVER executed blindly — returned as `extra_candidates` that `SelfRefWorldModel` +
    `PowerCritic` + `ConfidenceCritic` still evaluate strictly in 256-dim latent space:
      1. Immediate Nearby Recapture / Easy Capture (catches low-ship enemy/neutral planets
         sitting right next to stacked friendly garrisons).
      2. Surplus Stack Multi-Front Push (prevents late-game hoarding of massive ship stacks).
    """
    if not owned_idx:
        return []
    player = int(obs["player"] if isinstance(obs, dict) else obs.player)
    planets = obs["planets"] if isinstance(obs, dict) else obs.planets
    by_id = {int(p[P_ID]): p for p in planets}

    owned_info = []
    targets_info = []
    owned_set = set(owned_idx)
    for slot, pid in enumerate(pids):
        pid = int(pid)
        if pid < 0 or pid not in by_id:
            continue
        p = by_id[pid]
        info = (
            slot,
            int(p[P_OWNER]),
            float(p[P_X]),
            float(p[P_Y]),
            float(p[P_RADIUS]),
            float(p[P_SHIPS]),
            float(p[P_PROD]),
        )
        if slot in owned_set:
            if info[5] > 4.0:
                owned_info.append(info)
        elif info[1] != player:
            targets_info.append(info)

    if not owned_info or not targets_info:
        return []

    # Reflex 1: Guaranteed nearby recaptures & high-production easy captures (up to 3 pairs)
    scored_pairs = []
    for s, _, sx, sy, sr, s_ships, _ in owned_info:
        for t, t_own, tx, ty, tr, t_ships, t_prod in targets_info:
            dist = max(1.0, float(np.hypot(tx - sx, ty - sy)) - sr - tr)
            if dist > 48.0:
                continue
            travel = max(1.0, dist / MAX_SHIP_SPEED)
            is_enemy = t_own >= 0
            needed = t_ships + (t_prod * travel if is_enemy else 0.0) + 4.0
            frac = _ceil_fraction_bin(needed, s_ships, max_frac=0.85)
            if frac is None:
                continue
            # Strongly prioritize nearby weak enemies (recaptures!) and high-production planets
            val = (1.8 if is_enemy else 1.0) * (t_prod + 1.5) / ((dist + 6.0) * (1.0 + 0.015 * needed))
            scored_pairs.append((val, s, t, frac))

    scored_pairs.sort(key=lambda x: x[0], reverse=True)
    reflex_capture = []
    used_src, used_tgt = set(), set()
    for _, s, t, frac in scored_pairs:
        if s in used_src or t in used_tgt:
            continue
        reflex_capture.append((s, t, frac))
        used_src.add(s)
        used_tgt.add(t)
        if len(reflex_capture) >= 3:
            break

    # Reflex 2: Surplus-stack multi-front expansion / conversion (cures late-game stack hoarding)
    reflex_push = []
    stacked = sorted([o for o in owned_info if o[5] >= 35.0], key=lambda o: o[5], reverse=True)
    for s, _, sx, sy, sr, s_ships, _ in stacked[:4]:
        best_t, best_score, best_frac = None, -1.0, 0.50
        for t, t_own, tx, ty, tr, t_ships, t_prod in targets_info:
            dist = max(1.0, float(np.hypot(tx - sx, ty - sy)) - sr - tr)
            travel = max(1.0, dist / MAX_SHIP_SPEED)
            is_enemy = t_own >= 0
            needed = t_ships + (t_prod * travel if is_enemy else 0.0) + 4.0
            frac = _ceil_fraction_bin(needed, s_ships, max_frac=0.85)
            if frac is None:
                # Even if too tough for 1 planet, allow heavy stacks to apply pressure to closest enemy
                if is_enemy and s_ships >= 120.0:
                    frac = 0.65
                else:
                    continue
            # Prefer capturing high-prod planets & weakening enemies
            afford_pen = 1.0 + max(0.0, needed - 0.65 * s_ships) / 50.0
            sc = (1.7 if is_enemy else 1.0) * (t_prod + 1.5) / ((dist + 8.0) * afford_pen)
            if sc > best_score:
                best_score, best_t, best_frac = sc, t, max(frac, 0.30)
        if best_t is not None:
            reflex_push.append((s, best_t, best_frac))

    return [p for p in (reflex_capture, reflex_push) if p]


# =============================================================================
# 2. Live Kaggle-Compatible Agent (`RTLAgent`)
# =============================================================================

class RTLAgent:
    """Self-referential 256-dim latent dreaming agent with dual-critic risk-aware selection."""

    def __init__(
        self,
        brain,
        n_players=2,
        n_candidates=20,
        risk_beta=0.10,
        hold_penalty=0.0,
        select_temp=0.003,
        top_p=0.55,
        deterministic=False,
        lookahead=True,
        carry_runner_up=True,
        use_reflex_proposals=True,
        device="cpu",
        seed=0,
    ):
        self.brain = brain.to(device)
        self.brain.set_plastic_train(False)
        self.n_players = int(n_players)
        self.n_candidates = int(n_candidates)
        self.risk_beta = float(risk_beta)
        self.hold_penalty = float(hold_penalty)
        self.select_temp = float(select_temp)
        self.top_p = float(top_p)
        self.deterministic = bool(deterministic)
        self.lookahead = bool(lookahead)
        self.carry_runner_up = bool(carry_runner_up)
        self.use_reflex_proposals = bool(use_reflex_proposals)
        self.device = device
        self.rng = np.random.default_rng(seed)

        self.turns = None
        self.carried_intents = []   # [chosen_a_hat_1, runner_up_a_hat_1] from previous turn
        self.last_diag = {}         # latest turn's power, share, conf, utility, attention spotlight

    @classmethod
    def from_checkpoint(cls, ckpt_path=DEFAULT_BOOTSTRAP_CKPT, device="cpu", **kwargs):
        brain = RTLBrain.from_checkpoint(ckpt_path, device=device)
        return cls(brain=brain, device=device, **kwargs)

    def reset(self, seed=None):
        self.turns = None
        self.carried_intents = []
        self.last_diag = {}
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def choose_plan(self, z_local, z_dream, pmask, owned_idx, step=0, attn=None, extra_candidates=None):
        """Propose K plans, dream over (1,2,4,8,16,32), score with Dual Critics, and select."""
        self.brain.set_plastic_train(False)
        if not owned_idx:
            self.carried_intents = []
            return []

        if not self.lookahead:
            self.carried_intents = []
            return self.brain.proposer.greedy_plan(z_local, z_dream, pmask, owned_idx, gate_thresh=0.22)

        def _plan_key(plan):
            return tuple(sorted((int(s), int(t), round(float(f), 2)) for s, t, f in plan))

        reflex_keys = {_plan_key(p) for p in (extra_candidates or []) if p}
        carried_keys = set()
        if self.carried_intents:
            for iv in self.carried_intents:
                if iv is not None:
                    cp = self.brain.proposer.decode_intent(
                        z_local, z_dream, pmask, owned_idx, iv.unsqueeze(0) if iv.ndim == 1 else iv
                    )
                    if cp:
                        carried_keys.add(_plan_key(cp))

        candidates = self.brain.proposer.propose_candidates(
            z_local=z_local,
            z_dream=z_dream,
            pmask=pmask,
            owned_idx=owned_idx,
            carried_intents=self.carried_intents,
            extra_candidates=extra_candidates,
            n_candidates=self.n_candidates,
            rng=self.rng,
        )
        K = len(candidates)
        if K == 1:
            self.carried_intents = []
            return candidates[0]

        # 1. Encode all K candidate plans -> (K, 64)
        a_0 = self.brain.action_encoder.encode_plans(z_local, candidates)          # (K, 64)
        z_0 = z_dream.expand(K, -1)                                                # (K, 256)

        # 2. Autoregressive self-referential dreaming over (1, 2, 4, 8, 16, 32)
        pred = self.brain.world_model(z_0, a_0)
        z_seq = pred["z_seq"]                                                      # (K, 7, 256)
        a_seq = pred["a_seq"]                                                      # (K, 7, 64)
        a_hats = pred["a_hats"]                                                    # (K, 6, 64)

        # 3. Sequence Dual Critics: Power + WinProb + 15% 50t Ship-Share & Dream-Confidence
        pc_out = self.brain.power_critic(z_seq)
        power_score = (
            0.45 * pc_out["power"]
            + 0.40 * (2.0 * torch.sigmoid(pc_out["win_logit"]) - 1.0)
            + 0.15 * (2.0 * pc_out["share"] - 1.0)
        )                                                                          # (K,) in [-1, 1]
        conf = self.brain.confidence_critic(z_seq, a_seq)["conf"]                  # (K,) in (0, 1)

        # 4. Log-confidence risk-aware selection (`U = score + beta * ln(conf)`)
        eff_hold_pen = self.hold_penalty if step >= 30 else self.hold_penalty * 0.25
        chosen, runner_up, util, probs = select_candidate(
            power=power_score,
            conf=conf,
            beta=self.risk_beta,
            temp=self.select_temp,
            top_p=self.top_p,
            hold_penalty=eff_hold_pen,
            rng=self.rng,
            deterministic=self.deterministic,
        )

        # 5. Carry step-1 predicted self-action `a_hat_1` (chosen + optional runner-up Plan B!)
        next_intents = [a_hats[chosen, 0].detach()]
        if self.carry_runner_up and runner_up is not None:
            next_intents.append(a_hats[runner_up, 0].detach())
        self.carried_intents = next_intents

        chosen_key = _plan_key(candidates[chosen])
        concepts = self.brain.concept_axes(z_dream)[0].detach().cpu().numpy()      # (4,)
        self.last_diag = {
            "n_cands": K,
            "chosen": chosen,
            "is_hold": len(candidates[chosen]) == 0,
            "used_carried": chosen_key in carried_keys,
            "used_reflex": chosen_key in reflex_keys,
            "power": float(pc_out["power"][chosen].item()),
            "share": float(pc_out["share"][chosen].item()),
            "score": float(power_score[chosen].item()),
            "conf": float(conf[chosen].item()),
            "utility": float(util[chosen]),
            "prob": float(probs[chosen]),
            "concepts": concepts,                                                  # (4,)
            "attn": attn[0].detach().cpu().numpy() if attn is not None else None,  # (M, 44)
        }
        return candidates[chosen]

    @torch.no_grad()
    def __call__(self, obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else obs.step)
        player = int(obs["player"] if isinstance(obs, dict) else obs.player)
        planets = obs["planets"] if isinstance(obs, dict) else obs.planets
        if step == 0 or self.turns is None:
            self.turns = start_turns(planets, self.n_players)
            self.carried_intents = []

        toks = obs_to_tokens(obs, self.n_players, turns=self.turns)
        pids = toks["pids"]                                                        # (44,) int32
        pmask_np = toks["pmask"]                                                   # (44,) bool
        by_id = {int(p[P_ID]): p for p in planets}

        owned_idx = [
            s for s, pid in enumerate(pids)
            if pid >= 0 and int(by_id[int(pid)][P_OWNER]) == player and by_id[int(pid)][P_SHIPS] > 0
        ]
        if not owned_idx:
            self.carried_intents = []
            return []

        batch = {
            "planets": torch.from_numpy(toks["planets"]).unsqueeze(0).to(self.device),  # (1, 44, 146)
            "pmask": torch.from_numpy(pmask_np).unsqueeze(0).to(self.device),           # (1, 44)
            "global": torch.from_numpy(toks["global"]).unsqueeze(0).to(self.device),    # (1, 20)
        }
        z_local, z_global = self.brain.sensory(batch)                              # (1, 44, 32), (1, 64)
        z_dream, attn = self.brain.compressor(z_local, z_global, batch["pmask"])   # (1, 256), (1, M, 44)
        extra = propose_reflex_plans(obs, pids, owned_idx) if self.use_reflex_proposals else None

        plan = self.choose_plan(
            z_local, z_dream, batch["pmask"], owned_idx, step=step, attn=attn, extra_candidates=extra
        )
        if not plan:
            return []

        solver = TargetSolver(obs)
        moves = []
        remaining = {pid: int(row[P_SHIPS]) for pid, row in by_id.items()}
        for src_slot, tgt_slot, frac in plan:
            src_id, tgt_id = int(pids[src_slot]), int(pids[tgt_slot])
            garrison = remaining.get(src_id, 0)
            if garrison <= 0 or src_id == tgt_id:
                continue
            ships = max(1, min(garrison, int(round(garrison * float(frac)))))
            hit = solver.solve(src_id, tgt_id, ships)
            if hit is not None:
                moves.append([src_id, hit[0], ships])
                remaining[src_id] -= ships
        return moves


# =============================================================================
# 3. Reconsolidating Episodic Memory Bank (`EpisodicMemoryBank`)
# =============================================================================

class EpisodicMemoryBank:
    """Capped GPU episodic memory linking `256`-dim keys to real `replay_memory/` anchors.

    Features:
      - Exact global cosine search over ALL `M` stored keys (< 0.2ms on GPU for M=50,000!).
      - Hybrid retrieval batch: guaranteed exact top-`n_exact` matches (rare critical states
        are never missed!) + stochastic near-neighbors from top-256 + global rehearsal mix.
      - Reconsolidation-on-recall: overwrites recalled keys with freshly re-encoded `z_dream`.
      - Prototype merging (`cos > 0.985`): clusters redundant near-duplicates into centroids.
      - Smart sleep sweep: reconsolidates both high-importance stale memories and
        recently-adjacent neighborhoods, then prunes lowest-retention slots if over cap.
    """

    def __init__(
        self,
        replay_root,
        d_dream=D_DREAM,
        max_memories=50_000,
        cache_games=160,
        horizons=RTL_HORIZONS,
        device="cpu",
    ):
        self.replay_root = Path(replay_root)
        self.d_dream = int(d_dream)
        self.max_memories = int(max_memories)
        self.cache_games = int(cache_games)
        self.horizons = tuple(int(h) for h in horizons)
        self.device = device

        self.keys = torch.empty((0, self.d_dream), dtype=torch.float16, device=device)  # (M, 256) float16
        self.pointers = []                                                         # list[(game_file, t, player)]
        self.last_seen = np.empty(0, dtype=np.int64)                               # (M,) int64
        self.hits = np.empty(0, dtype=np.int32)                                    # (M,) int32
        self.importance = np.empty(0, dtype=np.float32)                            # (M,) float32
        self.wins = np.empty(0, dtype=np.float32)                                  # (M,) 1.0 if winner POV else 0.0
        self._bundle_cache = OrderedDict()                                         # LRU: game_file -> (Replay, fc, targets)
        self._mem_bundles = {}                                                     # dry-run in-memory bundles

    def __len__(self):
        return len(self.pointers)

    def get_bundle(self, game_file):
        """Fetch `(Replay, fc, targets)` using an LRU RAM cache to keep live turns fast."""
        if game_file in self._mem_bundles:
            return self._mem_bundles[game_file]
        if game_file in self._bundle_cache:
            self._bundle_cache.move_to_end(game_file)
            return self._bundle_cache[game_file]
        bundle = _load_game_bundle(self.replay_root, game_file, include_targets=True)
        self._bundle_cache[game_file] = bundle
        if len(self._bundle_cache) > self.cache_games:
            self._bundle_cache.popitem(last=False)
        return bundle

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "d_dream": self.d_dream,
                "keys": self.keys.cpu(),
                "pointers": self.pointers,
                "last_seen": self.last_seen,
                "hits": self.hits,
                "importance": self.importance,
                "wins": self.wins,
            },
            tmp,
        )
        tmp.replace(path)

    def load(self, path):
        path = Path(path)
        if not path.exists():
            return False
        data = torch.load(path, map_location="cpu", weights_only=False)
        if int(data.get("d_dream", -1)) != self.d_dream:
            return False
        self.keys = data["keys"].to(device=self.device, dtype=torch.float16)       # (M, 256) float16
        self.pointers = list(data["pointers"])
        self.last_seen = np.asarray(data["last_seen"], dtype=np.int64)             # (M,) int64
        self.hits = np.asarray(data["hits"], dtype=np.int32)                       # (M,) int32
        self.importance = np.asarray(data["importance"], dtype=np.float32)         # (M,) float32
        if "wins" in data:
            self.wins = np.asarray(data["wins"], dtype=np.float32)                 # (M,) float32
        else:
            self.wins = np.full(len(self.pointers), 0.5, dtype=np.float32)

        # Clone-safety: verify at least some linked replay files actually exist on this machine
        if self.pointers:
            step_chk = max(1, len(self.pointers) // 16)
            any_found = any(
                (self.replay_root / self.pointers[i][0]).exists()
                for i in range(0, len(self.pointers), step_chk)
            )
            if not any_found:
                self.keys = torch.empty((0, self.d_dream), dtype=torch.float16, device=self.device)
                self.pointers = []
                self.last_seen = np.empty(0, dtype=np.int64)
                self.hits = np.empty(0, dtype=np.int32)
                self.importance = np.empty(0, dtype=np.float32)
                self.wins = np.empty(0, dtype=np.float32)
                return False
        return True

    @torch.no_grad()
    def _encode_turns(self, brain, game, fc, turn_player_pairs, batch_size=256):
        """Encode a list of `(t, player)` pairs from one game into normalized `(N, 256)` float16 keys."""
        brain.set_plastic_train(False)
        p_list, m_list, g_list = [], [], []
        for t, player in turn_player_pairs:
            state = make_state(game, t)
            p, m, _ = planet_tokens(game, fc, t, player, state=state)
            p_list.append(p)
            m_list.append(m)
            g_list.append(global_token(game, fc, t, player))

        planets = torch.from_numpy(np.stack(p_list, axis=0))                       # (N, 44, 146) float32
        pmask = torch.from_numpy(np.stack(m_list, axis=0))                         # (N, 44) bool
        glob = torch.from_numpy(np.stack(g_list, axis=0))                          # (N, 20) float32

        out_keys = []
        for lo in range(0, len(turn_player_pairs), batch_size):
            hi = min(lo + batch_size, len(turn_player_pairs))
            b = {
                "planets": planets[lo:hi].to(self.device),                         # (b, 44, 146)
                "pmask": pmask[lo:hi].to(self.device),                             # (b, 44)
                "global": glob[lo:hi].to(self.device),                             # (b, 20)
            }
            zl, zg = brain.sensory(b)                                              # (b, 44, 32), (b, 64)
            zd, _ = brain.compressor(zl, zg, b["pmask"])                           # (b, 256)
            out_keys.append(F.normalize(zd.float(), dim=-1, eps=1e-6).to(torch.float16))
        return torch.cat(out_keys, dim=0)                                          # (N, 256) float16

    @torch.no_grad()
    def seed_from_replays(self, brain, index_rows, max_anchors=15_000, turns_per_game=10, seed=0):
        """Populate an initial diverse episodic memory bank from existing `replay_memory/` games."""
        from functions.forecast import forecast_path
        from functions.precompute import action_targets_path

        rng = random.Random(seed)
        # Prefer high-level games (kaggle_top10, elo_calibration, benchmark, sparring, rtl_life) + diverse scripted
        high_val = [r for r in index_rows if r.get("source", "") not in ("", "scripted_original")]
        other = [r for r in index_rows if r.get("source", "") in ("", "scripted_original")]
        rng.shuffle(high_val)
        rng.shuffle(other)
        ordered = high_val + other

        new_keys = []
        new_ptrs = []
        new_imp = []
        new_wins = []
        n_total = 0

        for row in ordered:
            if n_total >= max_anchors:
                break
            gfile = row["file"]
            if not (forecast_path(self.replay_root, gfile).exists() and action_targets_path(self.replay_root, gfile).exists()):
                continue
            try:
                game, fc, _ = _load_game_bundle(self.replay_root, gfile, include_targets=False)
            except Exception:
                continue
            T = len(game)
            if T < 6:
                continue

            # CRITICAL: Strictly 50/50 balanced winner + loser POVs so PowerCritic NEVER suffers positive-class collapse!
            half_k = max(1, min(turns_per_game // 2, T - 2))
            ts_win = np.linspace(1, T - 2, num=half_k, dtype=int).tolist()
            ts_los = np.linspace(1, T - 2, num=half_k, dtype=int).tolist()
            winner = int(row.get("winner", -1))
            rewards = row.get("rewards")
            if 0 <= winner < game.n_players:
                losers = [s for s in range(game.n_players) if s != winner]
                loser = rng.choice(losers)
                pairs = [(t, winner) for t in ts_win] + [(t, loser) for t in ts_los]
            else:
                # Tie or unknown winner: sample two distinct seats evenly
                s0 = rng.randrange(game.n_players)
                s1 = (s0 + 1) % game.n_players
                pairs = [(t, s0) for t in ts_win] + [(t, s1) for t in ts_los]

            keys_g = self._encode_turns(brain, game, fc, pairs)                    # (2*half_k, 256) float16
            base_imp = 1.3 if row.get("source", "") in ("kaggle_top10", "elo_calibration", "benchmark", "rtl_life") else 1.0
            new_keys.append(keys_g)
            for t, pl in pairs:
                new_ptrs.append((gfile, t, pl))
                # Slightly higher importance on mid-to-late decisive turns
                new_imp.append(base_imp * (0.8 + 0.4 * (t / max(T - 1, 1))))
                is_win = 1.0 if (rewards is not None and pl < len(rewards) and rewards[pl] == 1) else (1.0 if pl == winner else 0.0)
                new_wins.append(is_win)
            n_total += len(pairs)

        if not new_keys:
            return 0
        keys_cat = torch.cat(new_keys, dim=0)                                      # (N, 256) float16
        self._append_raw(keys_cat, new_ptrs, new_imp, step=0, new_wins=new_wins)
        self.prune_if_needed(step=0)
        return len(self.pointers)

    def _append_raw(self, new_keys, new_ptrs, new_imp, step, new_wins=None):
        n = len(new_ptrs)
        if n == 0:
            return
        self.keys = torch.cat([self.keys, new_keys.to(device=self.device, dtype=torch.float16)], dim=0)
        self.pointers.extend(new_ptrs)
        self.last_seen = np.concatenate([self.last_seen, np.full(n, step, dtype=np.int64)])
        self.hits = np.concatenate([self.hits, np.ones(n, dtype=np.int32)])
        self.importance = np.concatenate([self.importance, np.asarray(new_imp, dtype=np.float32)])
        w_arr = np.full(n, 0.5, dtype=np.float32) if new_wins is None else np.asarray(new_wins, dtype=np.float32)
        self.wins = np.concatenate([self.wins, w_arr])

    def prune_if_needed(self, step):
        """Synaptic pruning: drop lowest-retention entries whenever bank exceeds `max_memories`."""
        M = len(self.pointers)
        if M <= self.max_memories:
            return 0
        age = np.maximum(0, step - self.last_seen).astype(np.float32)              # (M,)
        age_norm = age / max(float(age.max()), 1.0)                                # (M,) in [0, 1]
        # Retention prioritizes strength (`hits`) + leverage (`importance`), gently decaying very old unused entries
        retention = np.log1p(self.hits.astype(np.float32)) + self.importance - 0.5 * age_norm  # (M,)
        keep_idx = np.sort(np.argsort(retention)[::-1][: self.max_memories]).copy()  # (max_memories,)
        keep_t = torch.from_numpy(keep_idx).to(self.device)
        self.keys = self.keys[keep_t].contiguous()                                 # (max_memories, 256)
        self.pointers = [self.pointers[i] for i in keep_idx]
        self.last_seen = self.last_seen[keep_idx]                                  # (max_memories,)
        self.hits = self.hits[keep_idx]                                            # (max_memories,)
        self.importance = self.importance[keep_idx]                                # (max_memories,)
        self.wins = self.wins[keep_idx]                                            # (max_memories,)
        return M - self.max_memories

    @torch.no_grad()
    def ingest_game(
        self,
        brain,
        game_file,
        game_bundle,
        hero_seat,
        row,
        step,
        stride=2,
        merge_thresh=0.985,
    ):
        """Encode a newly finished game, prototype-merge near-duplicates, append novel anchors, & prune.

        Returns `(n_added, n_merged, n_pruned, encoded_keys)` where `encoded_keys (N, 256)` can be
        passed directly into `sleep_reconsolidate_sweep(...)` for adjacent-neighborhood refresh!
        """
        game, fc, _ = game_bundle
        if game_file is None:
            game_file = f"__mem_game_{step}__"
            self._mem_bundles[game_file] = game_bundle
            # Keep at most 12 dry-run games in memory
            while len(self._mem_bundles) > 12:
                self._mem_bundles.pop(next(iter(self._mem_bundles)))
        else:
            self._bundle_cache[game_file] = game_bundle
            self._bundle_cache.move_to_end(game_file)

        T = len(game)
        if T < 3:
            return 0, 0, 0, torch.empty((0, self.d_dream), dtype=torch.float16, device=self.device)

        # Always include BOTH hero POV AND a contrasting opponent POV (50/50 win/loss balance!)
        winner = int(row.get("winner", -1))
        rewards = row.get("rewards")
        seats = [hero_seat]
        if 0 <= winner < game.n_players and winner != hero_seat:
            seats.append(winner)
        else:
            other_seats = [s for s in range(game.n_players) if s != hero_seat]
            if other_seats:
                seats.append(other_seats[0])

        pairs = [(t, s) for s in seats for t in range(0, T - 1, max(1, int(stride)))]
        new_keys = self._encode_turns(brain, game, fc, pairs)                      # (N, 256) float16

        def _seat_won(s):
            if rewards is not None and s < len(rewards):
                return 1.0 if rewards[s] == 1 else 0.0
            return 1.0 if s == winner else 0.0

        n_merged = 0
        add_idx = []
        if len(self.pointers) > 0:
            # Exact similarity against entire bank to detect near-duplicate prototypes
            sims = torch.matmul(new_keys.float(), self.keys.float().T)             # (N, M)
            max_sim, best_j = sims.max(dim=1)                                      # (N,), (N,)
            max_sim_np = max_sim.cpu().numpy()                                     # (N,)
            best_j_np = best_j.cpu().numpy()                                       # (N,)

            for i, (t, s) in enumerate(pairs):
                if max_sim_np[i] >= merge_thresh:
                    j = int(best_j_np[i])
                    # Prototype merge: nudge key toward centroid + increment strength + refresh pointer!
                    blended = 0.8 * self.keys[j].float() + 0.2 * new_keys[i].float()  # (256,)
                    self.keys[j] = F.normalize(blended, dim=0, eps=1e-6).to(torch.float16)
                    self.hits[j] += 1
                    self.last_seen[j] = step
                    self.importance[j] = max(float(self.importance[j]), 1.4)
                    self.pointers[j] = (game_file, t, s)
                    self.wins[j] = _seat_won(s)
                    n_merged += 1
                else:
                    add_idx.append(i)
        else:
            add_idx = list(range(len(pairs)))

        if add_idx:
            idx_t = torch.tensor(add_idx, dtype=torch.long, device=self.device)    # (A,)
            add_keys = new_keys[idx_t]                                             # (A, 256) float16
            add_ptrs = [(game_file, pairs[i][0], pairs[i][1]) for i in add_idx]
            add_imp = [1.5 if pairs[i][1] == winner else 1.25 for i in add_idx]
            add_wins = [_seat_won(pairs[i][1]) for i in add_idx]
            self._append_raw(add_keys, add_ptrs, add_imp, step=step, new_wins=add_wins)

        n_pruned = self.prune_if_needed(step=step)
        return len(add_idx), n_merged, n_pruned, new_keys

    @torch.no_grad()
    def query(
        self,
        query_z_dream,
        batch_size=32,
        n_exact=8,
        n_stochastic=16,
        top_pool=256,
        temp=0.12,
        step=0,
        rng=None,
    ):
        """Exact global top-`n_exact` + stochastic near-neighbors + random rehearsal retrieval.

        Returns:
            chosen_indices: list[int] memory bank row indices (pass back to `reconsolidate(...)`)
            batch:          collated GPU tensor dict of `AnchorHorizon` trajectories (or None)
        """
        M = len(self.pointers)
        if M == 0 or query_z_dream is None:
            return [], None

        rng = rng if rng is not None else np.random.default_rng()
        q = F.normalize(query_z_dream.detach().float().view(1, -1), dim=-1, eps=1e-6)  # (1, 256)

        # Exact global cosine similarity across ALL M memories (~0.15ms for M=50,000 on GPU!)
        sims = torch.matmul(self.keys.float(), q.T).squeeze(-1)                    # (M,)
        k_pool = min(M, max(top_pool, batch_size * 4))
        top_vals, top_idx = torch.topk(sims, k=k_pool)                             # (k_pool,), (k_pool,)
        top_vals_np = top_vals.cpu().numpy()                                       # (k_pool,)
        top_idx_np = top_idx.cpu().numpy()                                         # (k_pool,)

        chosen = []
        seen_buckets = set()  # deduplicate by (game_file, t // 10) for real diversity

        # 1. Guaranteed exact closest matches across the entire memory bank
        exact_target = min(n_exact, batch_size, M)
        leftover_pool = []
        for idx, val in zip(top_idx_np, top_vals_np):
            idx = int(idx)
            gf, t, _ = self.pointers[idx]
            bkey = (gf, t // 10)
            if len(chosen) < exact_target and bkey not in seen_buckets:
                chosen.append(idx)
                seen_buckets.add(bkey)
            else:
                leftover_pool.append((idx, float(val)))

        # 2. Stochastically sampled near-neighbors from the global top-256
        stoch_target = min(n_stochastic, batch_size - len(chosen))
        if stoch_target > 0 and leftover_pool:
            l_idx = np.array([x[0] for x in leftover_pool], dtype=np.int64)        # (L,)
            l_val = np.array([x[1] for x in leftover_pool], dtype=np.float32)      # (L,)
            logits = (l_val - l_val.max()) / max(float(temp), 1e-3)                # (L,)
            pr = np.exp(np.clip(logits, -30.0, 0.0))                               # (L,)
            pr /= pr.sum()
            draws = rng.choice(len(l_idx), size=min(len(l_idx), stoch_target * 2), replace=False, p=pr)
            for d in draws:
                if len(chosen) >= exact_target + stoch_target:
                    break
                idx = int(l_idx[d])
                gf, t, _ = self.pointers[idx]
                bkey = (gf, t // 10)
                if bkey not in seen_buckets:
                    chosen.append(idx)
                    seen_buckets.add(bkey)

        # 3. Balanced global rehearsal slice (50/50 win + loss anchors prevent critic single-class collapse!)
        chosen_set = set(chosen)
        need = max(0, min(batch_size, M) - len(chosen))
        if need > 0 and len(self.wins) == M:
            win_pool = np.flatnonzero(self.wins > 0.5)
            los_pool = np.flatnonzero(self.wins <= 0.5)
            # Counter-balance whichever class is under-represented in the local retrieval
            n_cur_win = sum(1 for i in chosen if self.wins[i] > 0.5)
            n_cur_los = len(chosen) - n_cur_win
            for _ in range(need * 3):
                if len(chosen) >= min(batch_size, M):
                    break
                want_win = (n_cur_win < n_cur_los) if (len(win_pool) > 0 and len(los_pool) > 0) else (len(win_pool) > 0)
                pool = win_pool if want_win else los_pool
                if len(pool) == 0:
                    idx = int(rng.integers(0, M))
                else:
                    idx = int(pool[int(rng.integers(0, len(pool)))])
                if idx not in chosen_set:
                    chosen.append(idx)
                    chosen_set.add(idx)
                    if self.wins[idx] > 0.5:
                        n_cur_win += 1
                    else:
                        n_cur_los += 1
        while len(chosen) < min(batch_size, M):
            idx = int(rng.integers(0, M))
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)

        # Build multi-horizon anchor samples from the linked replay files
        samples = []
        valid_indices = []
        for idx in chosen:
            gf, t, player = self.pointers[idx]
            try:
                game, fc, targets = self.get_bundle(gf)
                samples.append(make_anchor_sample(game, fc, targets, t, player, horizons=self.horizons))
                valid_indices.append(idx)
            except Exception:
                continue

        if not samples:
            return [], None

        self.hits[valid_indices] += 1
        self.last_seen[valid_indices] = step
        batch = collate(samples)
        batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
        return valid_indices, batch

    @torch.no_grad()
    def reconsolidate(self, indices, fresh_z_dreams, step):
        """Reconsolidation-on-recall: overwrite retrieved memory keys with fresh `z_dream` embeddings."""
        if not indices or fresh_z_dreams is None:
            return
        idx_t = torch.tensor(indices, dtype=torch.long, device=self.device)        # (B,)
        normed = F.normalize(fresh_z_dreams.detach().float(), dim=-1, eps=1e-6).to(torch.float16)  # (B, 256)
        self.keys[idx_t] = normed
        self.last_seen[indices] = step

    @torch.no_grad()
    def sleep_reconsolidate_sweep(self, brain, step, recent_keys=None, n_stale=128, n_adjacent=128):
        """Smart sleep reconsolidation: refresh high-value stale memories + recently-adjacent neighbors."""
        M = len(self.pointers)
        if M == 0:
            return 0

        targets = set()
        # Half A: High-value stale anchors ranked by `importance * log1p(hits) * age`
        age = np.maximum(0, step - self.last_seen).astype(np.float32)              # (M,)
        priority = self.importance * np.log1p(self.hits.astype(np.float32) + 1.0) * (age + 1.0)  # (M,)
        stale_order = np.argsort(priority)[::-1][: min(n_stale, M)]
        targets.update(int(i) for i in stale_order)

        # Half B: Adjacent memories close to the game just played (keeps local neighborhood sharp!)
        if recent_keys is not None and recent_keys.numel() > 0:
            # Take mean similarity against a sample of up to 32 recent game keys
            rk = recent_keys[:32].float()                                          # (R, 256)
            max_s = torch.matmul(self.keys.float(), rk.T).max(dim=1).values        # (M,)
            # Prefer memories that weren't JUST updated on this step
            not_fresh = torch.from_numpy(self.last_seen < step).to(self.device)
            max_s = max_s.masked_fill(~not_fresh, -2.0)
            k_adj = min(n_adjacent, int(not_fresh.sum().item()))
            if k_adj > 0:
                adj_idx = torch.topk(max_s, k=k_adj).indices.cpu().tolist()
                targets.update(adj_idx)

        if not targets:
            return 0

        # Group by game_file so each game bundle is touched at most once!
        by_game = {}
        for idx in targets:
            gf, t, pl = self.pointers[idx]
            by_game.setdefault(gf, []).append((idx, t, pl))

        refreshed = 0
        for gf, items in by_game.items():
            try:
                game, fc, _ = self.get_bundle(gf)
            except Exception:
                continue
            pairs = [(t, pl) for _, t, pl in items]
            idxs = [idx for idx, _, _ in items]
            fresh = self._encode_turns(brain, game, fc, pairs)                     # (len, 256) float16
            self.reconsolidate(idxs, fresh, step=step)
            refreshed += len(idxs)
        return refreshed
