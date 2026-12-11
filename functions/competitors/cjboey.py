"""Kaggle Rank #9 Gold Medal Competitor: CJBoey (Final LB Score: 1687.1).

Source: https://github.com/CJBoey/kaggle-orbit-wars
Architecture: End-to-end JAX/Flax self-play PPO ensemble (dedicated 2P feed-forward
and 4P recurrent LSTM checkpoints with observation schema v6, side-aim mask v2,
and engine-exact post-launch angle refinement).
"""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

_PACK_DIR = Path(__file__).resolve().parent / "_packs" / "cjboey"
_SHARED = None


def _get_runtime():
    global _SHARED
    if _SHARED is not None:
        return _SHARED

    if str(_PACK_DIR) not in sys.path:
        sys.path.insert(0, str(_PACK_DIR))

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax

    jax.config.update("jax_platforms", "cpu")

    cfg = json.loads((_PACK_DIR / "submission_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((_PACK_DIR / "model_manifest.json").read_text(encoding="utf-8"))
    ckpts = {}
    for k, entries in manifest.items():
        if entries:
            ckpts[int(k)] = _PACK_DIR / entries[0]["file"]

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        from runtime import EpisodeCache, SubmissionRuntime

        rt = SubmissionRuntime(
            temperature=float(cfg.get("temperature", 0.01)),
            checkpoint_paths=ckpts or None,
            own_fleet_inference=str(cfg.get("own_fleet_inference", "engine")),
            mask_version=int(cfg["mask_version"]) if cfg.get("mask_version") is not None else None,
            num_samples=int(cfg.get("num_samples", 16)),
        )
        _SHARED = (rt, EpisodeCache)
    return _SHARED


def make_agent():
    """Return an episode-isolated callable sharing the cached JAX/Flax runtime."""
    rt, ep_cls = _get_runtime()

    def _run(obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else getattr(obs, "step", 0))
        if step == 0 and hasattr(rt, "_episode"):
            rt._episode = ep_cls()
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return rt.act(obs, config)

    return _run


_DEFAULT = None


def agent(obs, config=None):
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = make_agent()
    return _DEFAULT(obs, config)
