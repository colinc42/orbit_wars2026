"""Run Orbit Wars games without the Kaggle wrapper's per-step overhead.

Calls Kaggle's official `orbit_wars.interpreter` directly, skipping schema
validation, per-step deep copies, and stdout capture. Useful for fast bot
benchmarking and replay generation.
"""

import contextlib
import io
import random

with contextlib.redirect_stdout(io.StringIO()):
    from kaggle_environments.envs.orbit_wars import orbit_wars as ow
    from kaggle_environments.utils import Struct

from pathlib import Path

from functions.competitors import list_competitors, load_competitor
from functions.scripted import SCRIPTED

DEFAULT_CONFIG = {"episodeSteps": 500, "actTimeout": 1, "shipSpeed": 6.0, "cometSpeed": 4.0}


def as_callable(spec):
    """Turn an agent spec into a fresh callable `agent(obs, config)`.

    Supported specs:
      - callable (returned as-is)
      - 'random', 'starter' (Kaggle built-ins)
      - any name in `functions/scripted.py` (e.g. 'lead-sniper', 'economist')
      - any competitor in `functions/competitors/` (e.g. 'subham_v14', 'subham_v18', 'neekhil_v2', 'kvatsa5')
      - path to any Kaggle submission `.py` file
    """
    if callable(spec):
        return spec
    if spec in ow.agents:
        builtin = ow.agents[spec]
        return lambda obs, config=None: builtin(obs)
    if spec in SCRIPTED:
        return SCRIPTED[spec]
    if spec in list_competitors() or (isinstance(spec, str) and spec.endswith(".py") and Path(spec).exists()):
        return load_competitor(spec)
    raise ValueError(f"Unknown agent spec: {spec!r}")


class _Env:
    """Minimal stand-in for kaggle_environments' Environment object."""

    def __init__(self, configuration):
        self.configuration = Struct(**configuration)
        self.info = {}
        self.done = True


class FastGame:
    def __init__(self, n_players=2, seed=None, **config):
        if n_players not in (2, 4):
            raise ValueError("Orbit Wars is a 2 or 4 player game")
        if seed is None:
            seed = random.randrange(2**31)
        self.n_players = n_players
        self.seed = seed
        self.env = _Env({**DEFAULT_CONFIG, **config, "seed": seed})
        self.state = [
            Struct(
                action=[],
                reward=0,
                info=Struct(),
                status="ACTIVE",
                observation=Struct(remainingOverageTime=60, step=0, player=i, planets=[], fleets=[]),
            )
            for i in range(n_players)
        ]
        self.state = ow.interpreter(self.state, self.env)
        self.env.done = False
        self.step_count = 0
        self.done = False

    @property
    def shared(self):
        return self.state[0].observation

    @property
    def planets(self):
        return self.shared.planets

    @property
    def fleets(self):
        return self.shared.fleets

    @property
    def rewards(self):
        return [s.reward for s in self.state]

    def observation(self, player):
        return self.state[player].observation

    def scores(self):
        """Total ships (planets + fleets) per player."""
        scores = [0] * self.n_players
        for p in self.planets:
            if p[1] != -1:
                scores[p[1]] += p[5]
        for f in self.fleets:
            scores[f[1]] += f[6]
        return scores

    def step(self, actions):
        if self.done:
            raise RuntimeError("Game is over")
        for s, action in zip(self.state, actions):
            s.action = action
        self.state = ow.interpreter(self.state, self.env)
        self.step_count += 1
        for s in self.state:
            s.observation.step = self.step_count
        self.done = (
            any(s.status != "ACTIVE" for s in self.state)
            or self.step_count >= self.env.configuration.episodeSteps - 1
        )
        self.env.done = self.done
        return self.done

    def run(self, agents):
        """Play to completion with `agents` (callables or specs). Returns final rewards."""
        callables = [as_callable(a) for a in agents]
        while not self.done:
            self.step([agent(self.observation(i), self.env.configuration) for i, agent in enumerate(callables)])
        return self.rewards
