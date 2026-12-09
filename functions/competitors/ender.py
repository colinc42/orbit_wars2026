"""Kaggle Rank #8 Gold Medal Competitor: Ender (sinkingpoint, Final LB Score: 1701.0).

Source: https://github.com/sinking-point/ender (CC BY 4.0)
Architecture: Deep PyTorch PPO policy with tangent-interval orbital geometry (2P & 4P models).

Exposes `make_agent()` so `functions/competitors.py` caches the loaded PyTorch weights once
per process while starting cleanly on each new episode. Tree-search overage burning is
disabled by default (`ORBIT_WARS_MODEL_SEARCH_MIN_OVERAGE_S=9999`) so CPU turns stay fast
(~40-80 ms/turn) and deterministic under FastGame (where `remainingOverageTime` is constant).
"""

import contextlib
import io
import os
import sys
from pathlib import Path

_PACK_DIR = Path(__file__).resolve().parent / "_packs" / "ender"
_SHARED_DUAL = None


def _get_dual_agent():
    global _SHARED_DUAL
    if _SHARED_DUAL is not None:
        return _SHARED_DUAL

    if str(_PACK_DIR) not in sys.path:
        sys.path.insert(0, str(_PACK_DIR))

    os.environ.setdefault("ORBIT_WARS_DEVICE", "cpu")
    os.environ.setdefault("ORBIT_WARS_CPU_THREADS", "1")
    os.environ.setdefault("ORBIT_WARS_LOG_TIMING", "0")
    os.environ.setdefault("ORBIT_WARS_TARGET_METHOD", "interval")
    os.environ.setdefault("ORBIT_WARS_INTERVAL_GEOMETRY", "tangent")
    os.environ.setdefault("ORBIT_WARS_SAMPLING_MODE", "mixed")
    os.environ.setdefault("ORBIT_WARS_SAMPLING_MODE_2P", "mixed")
    os.environ.setdefault("ORBIT_WARS_SAMPLING_MODE_4P", "mixed")
    os.environ.setdefault("ORBIT_WARS_MODEL_SEARCH_ADAPTIVE_HORIZON", "0")
    os.environ.setdefault("ORBIT_WARS_MODEL_SEARCH_MIN_OVERAGE_S", "9999.0")

    from orbit_wars_pt.kaggle_adapter import KaggleOrbitWarsDualPolicyAgent

    _SHARED_DUAL = KaggleOrbitWarsDualPolicyAgent(
        _PACK_DIR / "checkpoint_4p.pt",
        _PACK_DIR / "checkpoint_2p.pt",
        use_student_for_search_4p=True,
        use_student_for_search_2p=True,
        device=os.environ.get("ORBIT_WARS_DEVICE", "cpu"),
        greedy=False,
        sampling_mode="mixed",
        sampling_mode_4p="mixed",
        sampling_mode_2p="mixed",
        target_method="interval",
        model_search_steps_4p=0,
        model_search_steps_2p=0,
    )
    return _SHARED_DUAL


def make_agent():
    """Return an episode-isolated callable sharing the cached PyTorch weights."""
    dual = _get_dual_agent()

    def _run(obs, config=None):
        # Suppress occasional diagnostic prints from interval/forecast mismatch checks
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return dual(obs, config)

    return _run


_DEFAULT = None


def agent(obs, config=None):
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = make_agent()
    return _DEFAULT(obs, config)
