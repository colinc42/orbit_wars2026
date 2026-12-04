"""Open-source Kaggle Orbit Wars competitor agents + Elo rating estimator.

Auto-discovers every `.py` Kaggle submission placed in `functions/competitors/`.
Drop any Kaggle `submission.py` (exposing `agent(obs, config=None)`) into that
folder and it immediately becomes available by filename stem across `eval_bots.py`,
`generate_custom_replays.py`, and `fastsim.py`.

Each competitor runs inside a fresh isolated module namespace per game so
module-level caches never leak across games or between seats.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

COMPETITORS_DIR = Path(__file__).resolve().parent / "competitors"
ANCHORS_FILE = COMPETITORS_DIR / "elo_anchors.json"

# Official Kaggle Orbit Wars leaderboard anchor rating (documented in subham007/orbit-wars-v14)
DEFAULT_ANCHOR_NAME = "subham_v14"
DEFAULT_ANCHOR_ELO = 1224.0
ELO_SCALE = 400.0 / math.log(10.0)


def list_competitors():
    """Return sorted names of all `.py` competitor agents in `functions/competitors/`."""
    if not COMPETITORS_DIR.exists():
        return []
    return sorted(p.stem for p in COMPETITORS_DIR.glob("*.py") if not p.name.startswith("_"))


def _load_fresh_agent_fn(path):
    """Load a Kaggle submission `.py` in a fresh isolated module and return its callable."""
    mod_name = f"_competitor_{path.stem}_{id(object())}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("agent", "act", "main"):
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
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
# Anchored Bradley-Terry / Elo Rating Estimator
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
    if anchor_name not in names:
        anchor_name = names[0]
    free_names = [n for n in names if n != anchor_name]
    idx = {n: i for i, n in enumerate(free_names)}

    def nll(theta):
        def rating(name):
            return anchor_elo if name == anchor_name else theta[idx[name]]

        loss = 0.5 * reg * float(np.sum((theta - anchor_elo) ** 2)) / (ELO_SCALE ** 2)
        for a, b, wa, wb, t in records:
            n = wa + wb + t
            if n <= 0:
                continue
            sa = wa + 0.5 * t
            p = float(_sigmoid((rating(a) - rating(b)) / ELO_SCALE))
            p = min(max(p, 1e-9), 1.0 - 1e-9)
            loss -= sa * math.log(p) + (n - sa) * math.log(1.0 - p)
        return loss

    res = minimize(nll, np.full(len(free_names), anchor_elo, dtype=np.float64), method="BFGS")
    elos = {anchor_name: round(float(anchor_elo), 1)}
    for n, val in zip(free_names, res.x):
        elos[n] = round(float(val), 1)
    return elos


def estimate_agent_elo(results, opponent_elos, prior_elo=1000.0, prior_weight=0.25):
    """Estimate `(elo, se)` for one evaluated agent against calibrated opponents.

    Args:
        results:       list of `(opponent_name, wins, losses, ties)`.
        opponent_elos: dict `{opponent_name: elo}`.
    Returns:
        `(estimated_elo, standard_error)` floats.
    """
    valid = [(opponent_elos[o], w, l, t) for o, w, l, t in results if o in opponent_elos and (w + l + t) > 0]
    if not valid:
        return float("nan"), float("nan")

    def nll(r_arr):
        r = float(r_arr[0])
        # Weak Gaussian prior prevents +/- inf if the agent scores 100% or 0% across all bots.
        loss = prior_weight * 0.5 * ((r - prior_elo) / 400.0) ** 2
        for r_opp, w, l, t in valid:
            n = w + l + t
            s = w + 0.5 * t
            p = float(_sigmoid((r - r_opp) / ELO_SCALE))
            p = min(max(p, 1e-9), 1.0 - 1e-9)
            loss -= s * math.log(p) + (n - s) * math.log(1.0 - p)
        return loss

    res = minimize(nll, np.array([prior_elo], dtype=np.float64), method="BFGS")
    r_hat = float(res.x[0])

    # Fisher information -> asymptotic standard error in Elo points
    info = prior_weight / (400.0 ** 2)
    for r_opp, w, l, t in valid:
        n = w + l + t
        p = float(_sigmoid((r_hat - r_opp) / ELO_SCALE))
        info += n * p * (1.0 - p) / (ELO_SCALE ** 2)
    se = 1.0 / math.sqrt(max(info, 1e-9))
    return round(r_hat, 1), round(se, 1)


def load_elo_anchors(path=ANCHORS_FILE):
    """Load saved calibrated opponent Elo dict from JSON (or empty dict if not calibrated yet)."""
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("elos", {})


def save_elo_anchors(elos, records, anchor_name=DEFAULT_ANCHOR_NAME, anchor_elo=DEFAULT_ANCHOR_ELO, path=ANCHORS_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "anchor": {anchor_name: anchor_elo},
        "elos": elos,
        "records": [
            {"a": a, "b": b, "wins_a": wa, "wins_b": wb, "ties": t}
            for a, b, wa, wb, t in records
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
