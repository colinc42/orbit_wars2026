"""Open-source Kaggle Orbit Wars competitor agents + calibrated Elo & Kaggle rank estimator.

Auto-discovers every `.py` Kaggle submission placed in `functions/competitors/`
(ignoring `_*.py` helpers and `_packs/` asset directories). Drop any Kaggle
`submission.py` (exposing `agent(obs, config=None)`) into that folder and it
immediately becomes available across `eval_bots.py`, `generate_custom_replays.py`,
and `fastsim.py`.

Isolation & weight caching:
  - Plain standalone submissions are reloaded in a fresh isolated module on
    `step == 0` so module-level caches never leak across games or seats.
  - Packaged neural submissions that expose a `make_agent()` factory are imported
    once per process (keeping heavy model weights cached in RAM) and call
    `make_agent()` on every `step == 0` / `reset()` for clean per-game isolation.
"""

import importlib.util
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

COMPETITORS_DIR = Path(__file__).resolve().parent / "competitors"
ANCHORS_FILE = COMPETITORS_DIR / "elo_anchors.json"
LEADERBOARD_CURVE_FILE = COMPETITORS_DIR / "kaggle_leaderboard_curve.json"

# Fallback single-anchor rating (documented in subham007/orbit-wars-v14)
DEFAULT_ANCHOR_NAME = "subham_v14"
DEFAULT_ANCHOR_ELO = 1224.0
ELO_SCALE = 400.0 / math.log(10.0)

# Verified official final Kaggle Orbit Wars leaderboard scores (4,729 teams, 2026-12-08 endpoint).
# Only includes exact end-of-competition final submissions (not early-competition public notebooks).
KAGGLE_FINAL_ANCHORS = {
    "hober_malloc": 1800.1, # #2    Hober Malloc (SimJeg) — Gold Medal
    "ender": 1701.0,        # #8    Ender (sinkingpoint) — Gold Medal
    "cjboey": 1687.1,       # #9    CJBoey — Gold Medal
    "luca": 1640.0,         # #13   Luca (yijiey) — Gold Medal
    "mors_v45": 1152.3,     # #203  MISIS puBERTat (mors1337) — Silver Medal
    "erdem_cmaes": 832.6,   # #1624 erdemcelik0
}

# Process-level cache of `make_agent` factories for heavy neural competitors.
_FACTORY_CACHE = {}


def list_competitors():
    """Return sorted names of all `.py` competitor agents in `functions/competitors/`."""
    if not COMPETITORS_DIR.exists():
        return []
    return sorted(p.stem for p in COMPETITORS_DIR.glob("*.py") if not p.name.startswith("_"))


def _load_module(path):
    mod_name = f"_competitor_{path.stem}_{id(object())}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules during exec so `@dataclass` + `from __future__ import annotations` works.
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _wrap_arity(fn):
    """Adapt 1-arg Kaggle `agent(obs)` submissions so they also accept `(obs, config=None)`."""
    try:
        params = list(inspect.signature(fn).parameters.values())
        accepts_two = len(params) >= 2 or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    except (TypeError, ValueError):
        accepts_two = True
    if accepts_two:
        return fn
    return lambda obs, config=None: fn(obs)


def _load_fresh_agent_fn(path):
    """Load a Kaggle submission `.py` and return a fresh per-episode callable."""
    resolved = str(Path(path).resolve())
    cached = _FACTORY_CACHE.get(resolved)
    if cached is not None:
        return _wrap_arity(cached())

    mod = _load_module(Path(path))
    factory = getattr(mod, "make_agent", None)
    if callable(factory):
        _FACTORY_CACHE[resolved] = factory
        return _wrap_arity(factory())

    for attr in ("agent", "act", "main"):
        fn = getattr(mod, attr, None)
        if callable(fn):
            return _wrap_arity(fn)
    raise ValueError(f"No callable agent(obs, config) found in {path}")


class CompetitorAgent:
    """Isolated wrapper around a Kaggle submission `.py` with automatic turn-0 reset."""

    def __init__(self, name, path=None):
        self.name = name
        self.path = Path(path) if path is not None else (COMPETITORS_DIR / f"{name}.py")
        if not self.path.exists():
            raise FileNotFoundError(f"Competitor agent not found: {self.path}")
        self._fn = None

    def reset(self, seed=None):
        self._fn = _load_fresh_agent_fn(self.path)

    def __call__(self, obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else getattr(obs, "step", 0))
        if self._fn is None or step == 0:
            self._fn = _load_fresh_agent_fn(self.path)
        return self._fn(obs, config)


def load_competitor(name):
    """Return a fresh `CompetitorAgent` instance for `name` (filename stem or `.py` path)."""
    p = Path(name)
    if p.suffix == ".py" and p.exists():
        return CompetitorAgent(p.stem, p)
    return CompetitorAgent(name)


# -----------------------------------------------------------------------------
# Bradley-Terry / Elo Rating & Multi-Anchor Kaggle Calibration
# -----------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_pool_elos(records, anchor_name=DEFAULT_ANCHOR_NAME, anchor_elo=DEFAULT_ANCHOR_ELO, reg=1e-3):
    """Fit joint MLE Elo ratings for a round-robin pool, pinning `anchor_name = anchor_elo`.

    Args:
        records: list of `(agent_a, agent_b, wins_a, wins_b, ties)` tuples.
    Returns:
        dict `{agent_name: float_elo}`.
    """
    names = sorted({a for a, _, _, _, _ in records} | {b for _, b, _, _, _ in records})
    if not names:
        return {}
    if anchor_name not in names:
        anchor_name = names[0]
    free_names = [n for n in names if n != anchor_name]
    idx = {n: i for i, n in enumerate(free_names)}
    edges = [
        (idx.get(a, -1), idx.get(b, -1), float(wa + 0.5 * t), float(wa + wb + t))
        for a, b, wa, wb, t in records
        if (wa + wb + t) > 0
    ]

    def nll_and_grad(theta):
        diff_prior = theta - anchor_elo
        loss = 0.5 * reg * float(np.sum(diff_prior ** 2)) / (ELO_SCALE ** 2)
        grad = (reg / (ELO_SCALE ** 2)) * diff_prior
        for ia, ib, sa, n in edges:
            ra = anchor_elo if ia < 0 else theta[ia]
            rb = anchor_elo if ib < 0 else theta[ib]
            z = (ra - rb) / ELO_SCALE
            # Stable log-sigmoid NLL: -sa * log(sig(z)) - (n - sa) * log(sig(-z))
            p = float(_sigmoid(z))
            loss += n * float(np.logaddexp(0.0, z)) - sa * z
            g = (n * p - sa) / ELO_SCALE
            if ia >= 0:
                grad[ia] += g
            if ib >= 0:
                grad[ib] -= g
        return loss, grad

    res = minimize(
        nll_and_grad,
        np.full(len(free_names), anchor_elo, dtype=np.float64),
        jac=True,
        method="BFGS",
    )
    elos = {anchor_name: round(float(anchor_elo), 1)}
    for n, val in zip(free_names, res.x):
        elos[n] = round(float(val), 1)
    return elos


def fit_calibrated_elos(
    records,
    anchors=None,
    fallback_anchor=DEFAULT_ANCHOR_NAME,
    fallback_elo=DEFAULT_ANCHOR_ELO,
    reg=1e-3,
):
    """Fit Bradley-Terry strengths on `records` and affine-calibrate to official Kaggle scores.

    When >= 2 verified Kaggle anchors are present in the pool, fits a positive affine map
    `E = slope * r_bt + intercept` by least squares across those anchors and returns the
    matching logistic scale `elo_scale = ELO_SCALE * slope` so all pairwise win-rate
    probabilities `sigmoid((E_a - E_b) / elo_scale)` remain exact.

    Returns:
        `(elos_dict, meta_dict)` where `meta_dict` includes `elo_scale`, `anchors_used`,
        `slope`, `r2`, and `rmse`.
    """
    names = sorted({a for a, _, _, _, _ in records} | {b for _, b, _, _, _ in records})
    if not names:
        return {}, {"elo_scale": ELO_SCALE, "anchors_used": {}, "slope": 1.0, "r2": float("nan"), "rmse": float("nan")}

    raw_anchor = fallback_anchor if fallback_anchor in names else names[0]
    raw = fit_pool_elos(records, anchor_name=raw_anchor, anchor_elo=1000.0, reg=reg)

    anchor_map = KAGGLE_FINAL_ANCHORS if anchors is None else anchors
    used = {n: float(anchor_map[n]) for n in names if n in anchor_map}

    if len(used) >= 2:
        xs = np.array([raw[n] for n in used], dtype=np.float64)
        ys = np.array([used[n] for n in used], dtype=np.float64)
        x_var = float(np.var(xs))
        if x_var > 1e-6:
            slope = float(np.cov(xs, ys, ddof=0)[0, 1] / x_var)
            # Clamp slope to sensible positive range so noisy small samples never invert the ladder
            slope = max(0.35, min(2.5, slope))
            intercept = float(np.mean(ys) - slope * np.mean(xs))
            elos = {n: round(float(slope * raw[n] + intercept), 1) for n in names}
            preds = slope * xs + intercept
            ss_res = float(np.sum((ys - preds) ** 2))
            ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
            rmse = math.sqrt(ss_res / len(ys))
            meta = {
                "calibration": "multi_anchor_affine",
                "elo_scale": round(float(ELO_SCALE * slope), 4),
                "slope": round(float(slope), 4),
                "anchors_used": used,
                "r2": round(float(r2), 4),
                "rmse": round(float(rmse), 1),
            }
            return elos, meta

    # Single-anchor fallback
    if len(used) == 1:
        single_name, single_elo = next(iter(used.items()))
    else:
        single_name, single_elo = raw_anchor, float(fallback_elo)
    elos = fit_pool_elos(records, anchor_name=single_name, anchor_elo=single_elo, reg=reg)
    meta = {
        "calibration": "single_anchor",
        "elo_scale": round(float(ELO_SCALE), 4),
        "slope": 1.0,
        "anchors_used": {single_name: single_elo},
        "r2": float("nan"),
        "rmse": 0.0,
    }
    return elos, meta


def estimate_agent_elo(results, opponent_elos, prior_elo=1000.0, prior_weight=0.25, elo_scale=ELO_SCALE):
    """Estimate `(elo, se)` for one evaluated agent against calibrated opponents.

    Args:
        results:       list of `(opponent_name, wins, losses, ties)`.
        opponent_elos: dict `{opponent_name: elo}`.
        elo_scale:     logistic denominator matching the calibrated ladder (defaults to standard Elo).
    Returns:
        `(estimated_elo, standard_error)` floats.
    """
    valid = [(opponent_elos[o], w, l, t) for o, w, l, t in results if o in opponent_elos and (w + l + t) > 0]
    if not valid:
        return float("nan"), float("nan")

    scale = float(elo_scale) if elo_scale and elo_scale > 0 else ELO_SCALE
    prior_sigma = 2.302585 * scale  # ~400 Elo points in the ladder's calibrated scale

    def nll(r_arr):
        r = float(r_arr[0])
        # Weak Gaussian prior prevents +/- inf if the agent scores 100% or 0% across all bots.
        loss = prior_weight * 0.5 * ((r - prior_elo) / prior_sigma) ** 2
        for r_opp, w, l, t in valid:
            n = w + l + t
            s = w + 0.5 * t
            p = float(_sigmoid((r - r_opp) / scale))
            p = min(max(p, 1e-9), 1.0 - 1e-9)
            loss -= s * math.log(p) + (n - s) * math.log(1.0 - p)
        return loss

    init_r = float(np.mean([r_opp for r_opp, _, _, _ in valid]))
    res = minimize(nll, np.array([init_r], dtype=np.float64), method="BFGS")
    r_hat = float(res.x[0])

    # Fisher information -> asymptotic standard error in calibrated rating points
    info = prior_weight / (prior_sigma ** 2)
    for r_opp, w, l, t in valid:
        n = w + l + t
        p = float(_sigmoid((r_hat - r_opp) / scale))
        info += n * p * (1.0 - p) / (scale ** 2)
    se = 1.0 / math.sqrt(max(info, 1e-9))
    return round(r_hat, 1), round(se, 1)


def load_elo_ladder(path=ANCHORS_FILE):
    """Load `(elos_dict, elo_scale, meta_dict)` from `elo_anchors.json`."""
    path = Path(path)
    if not path.exists():
        return {}, ELO_SCALE, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    elos = data.get("elos", {})
    meta = data.get("meta", {})
    elo_scale = float(meta.get("elo_scale", data.get("elo_scale", ELO_SCALE)))
    return elos, elo_scale, meta


def load_elo_anchors(path=ANCHORS_FILE):
    """Load saved calibrated opponent Elo dict from JSON (or empty dict if not calibrated yet)."""
    elos, _, _ = load_elo_ladder(path)
    return elos


def save_elo_anchors(
    elos,
    records,
    anchor_name=DEFAULT_ANCHOR_NAME,
    anchor_elo=DEFAULT_ANCHOR_ELO,
    path=ANCHORS_FILE,
    meta=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    elo_scale = float(meta.get("elo_scale", ELO_SCALE))
    payload = {
        "anchor": meta.get("anchors_used", {anchor_name: anchor_elo}),
        "elo_scale": round(elo_scale, 4),
        "meta": meta,
        "elos": elos,
        "records": [
            {"a": a, "b": b, "wins_a": wa, "wins_b": wb, "ties": t}
            for a, b, wa, wb, t in records
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# -----------------------------------------------------------------------------
# Final Kaggle Leaderboard Standing Estimator (4,729-team official curve)
# -----------------------------------------------------------------------------

def estimate_kaggle_standing(score, curve_path=LEADERBOARD_CURVE_FILE):
    """Map an estimated Kaggle rating to `(rank, total_teams, top_pct, medal)` via final LB curve."""
    curve_path = Path(curve_path)
    if not curve_path.exists() or score != score:
        return None
    data = json.loads(curve_path.read_text(encoding="utf-8"))
    curve = data.get("curve", [])
    total = int(data.get("total_teams", 4729))
    if not curve:
        return None

    # Curve is ordered by ascending rank -> descending score
    scores_desc = [float(pt["score"]) for pt in curve]
    ranks = [int(pt["rank"]) for pt in curve]

    if score >= scores_desc[0]:
        est_rank = 1
    elif score <= scores_desc[-1]:
        est_rank = total
    else:
        # Linear interpolation in descending score array
        est_rank = total
        for i in range(len(scores_desc) - 1):
            hi_s, lo_s = scores_desc[i], scores_desc[i + 1]
            if hi_s >= score >= lo_s:
                frac = 0.0 if hi_s == lo_s else (hi_s - score) / (hi_s - lo_s)
                est_rank = max(1, min(total, int(round(ranks[i] + frac * (ranks[i + 1] - ranks[i])))))
                break

    medals = data.get("medals", {})
    if est_rank <= int(medals.get("gold", {}).get("max_rank", 19)):
        medal = "Gold"
    elif est_rank <= int(medals.get("silver", {}).get("max_rank", 236)):
        medal = "Silver"
    elif est_rank <= int(medals.get("bronze", {}).get("max_rank", 472)):
        medal = "Bronze"
    else:
        medal = "None"

    return {
        "rank": est_rank,
        "total_teams": total,
        "top_pct": round(100.0 * est_rank / total, 2),
        "medal": medal,
    }
