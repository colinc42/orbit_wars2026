"""Kaggle Rank #203 Silver Medal Competitor: MISIS puBERTat v45_turtle (Final LB: 1152.3).

Source: https://github.com/MorS1337/orbit-wars
Architecture: Exact forward-projection model-based flow planner with multi-size commit tiers
and SPSA-tuned 2P/4P parameters.
"""

import importlib.util
import sys
from pathlib import Path

_PACK_DIR = Path(__file__).resolve().parent / "_packs" / "mors_v45"
_MOD = None


def _get_mod():
    global _MOD
    if _MOD is None:
        if str(_PACK_DIR) not in sys.path:
            sys.path.insert(0, str(_PACK_DIR))
        mod_name = "_mors_v45_main"
        spec = importlib.util.spec_from_file_location(mod_name, _PACK_DIR / "main.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _MOD = mod
    return _MOD


def make_agent():
    mod = _get_mod()

    def _run(obs, config=None):
        step = int(obs["step"] if isinstance(obs, dict) else getattr(obs, "step", 0))
        if step == 0 and hasattr(mod, "_STATE"):
            mod._STATE = None
        return mod.agent(obs)

    return _run


def agent(obs, config=None):
    return make_agent()(obs, config)
