"""Canonical player-POV state representation: 44 planet tokens + 1 global token.

Fleets are not fed as separate tokens: their exact 50-turn future impact is
rolled up into each planet token's 13-bucket forecast block (`forecast.py`).

Canonical point of view:
  - Positions and velocities are rotated in quarter-turns so `player`'s starting
    planet sits in the top-right quadrant (x > 50, y > 50).
  - Raw player IDs never appear as features; owners become relative classes:
      0: neutral
      1: me
      2: enemy+1 (one quarter-turn anticlockwise from me)
      3: enemy+2 (opposite me — always the enemy in 2-player games)
      4: enemy+3 (one quarter-turn clockwise from me)

Both replay training (`planet_tokens` / `global_token`) and live game inference
(`obs_to_tokens`) go through the exact same packing functions.
"""

import numpy as np

from functions.forecast import BUCKETS, N_BUCKETS, forecast
from functions.sim import (
    CENTER,
    F_OWNER,
    F_SHIPS,
    MAX_COMET_PATH,
    P_ID,
    P_OWNER,
    P_PROD,
    P_RADIUS,
    P_SHIPS,
    P_X,
    P_Y,
    ROTATION_RADIUS_LIMIT,
    copy_state,
    make_state,
    make_state_from_obs,
    planet_end_positions,
)

# Tensor dimensions
N_SLOTS = 44           # up to 40 base planets + 4 active comets
N_CLASSES = 5          # neutral, me, enemy+1, enemy+2, enemy+3
N_PLAYER_CLASSES = 4   # me, enemy+1, enemy+2, enemy+3

# Feature scaling constants
SHIP_SCALE = 8.0               # log1p(ships) / 8
POSITION_SCALE = 50.0          # (x - 50) / 50 -> [-1, 1]
VELOCITY_SCALE = 4.0           # comets move 4.0 units/turn (fastest entity)
RADIUS_SCALE = 3.0
PRODUCTION_SCALE = 5.0
TOTAL_PRODUCTION_SCALE = 50.0
STEP_SCALE = 500.0
ANGULAR_VELOCITY_SCALE = 0.05
COMET_SPAWN_STATES = (50, 150, 250, 350, 450)
COMET_WAIT_SCALE = 100.0

# Symmetric home-planet offsets within a 4-planet group (matching engine init)
HOME_OFFSET = {2: (0, 3), 4: (0, 1, 2, 3)}
CLASS_NAMES = ("neutral", "me", "enemy+1", "enemy+2", "enemy+3")

# Planet token layout (146 total features)
CURRENT_FEATS = 11 + N_CLASSES                   # 16
INCOMING_FEATS = N_BUCKETS * N_PLAYER_CLASSES    # 52  (13 x 4)
PROJ_OWNER_FEATS = N_BUCKETS * N_CLASSES         # 65  (13 x 5)
PROJ_SHIPS_FEATS = N_BUCKETS                     # 13
PLANET_FEATS = CURRENT_FEATS + INCOMING_FEATS + PROJ_OWNER_FEATS + PROJ_SHIPS_FEATS  # 146

# Column markers inside a planet token (used by masked pretraining in encoder.py)
COL_SHIPS = 9
COL_OWNER_START = 11
COL_OWNER_END = 16
COL_FORECAST_START = CURRENT_FEATS               # 16

# Global token layout (20 total features)
GLOBAL_BASE_FEATS = 12
GLOBAL_FEATS = GLOBAL_BASE_FEATS + 2 * N_PLAYER_CLASSES  # 20


# -----------------------------------------------------------------------------
# Symmetry & owner-class transforms
# -----------------------------------------------------------------------------

def rotate_quarter_turns(dx, dy, k):
    """Rotate (dx, dy) anticlockwise by k quarter-turns. Works on scalars or arrays."""
    for _ in range(int(k) % 4):
        dx, dy = -dy, dx
    return dx, dy


def start_turns(planets0, n_players):
    """(n_players,) int64: quarter-turns bringing each player's home planet to (x > 50, y > 50)."""
    owner_of = {int(p[P_ID]): int(p[P_OWNER]) for p in planets0}
    xy_of = {int(p[P_ID]): (p[P_X], p[P_Y]) for p in planets0}
    offsets = HOME_OFFSET[n_players]

    for base in range(0, len(planets0) - 3, 4):
        if all(owner_of.get(base + off) == player for player, off in enumerate(offsets)):
            break
    else:
        raise ValueError("no symmetric group of starting planets found at state 0")

    turns = np.zeros(n_players, dtype=np.int64)
    for player, off in enumerate(offsets):
        x, y = xy_of[base + off]
        for k in range(4):
            dx, dy = rotate_quarter_turns(x - CENTER, y - CENTER, k)
            if dx > 0 and dy > 0:
                turns[player] = k
                break
    return turns


def game_turns(game):
    """Cached `start_turns` for a Replay."""
    turns = getattr(game, "_start_turns", None)
    if turns is None:
        turns = game._start_turns = start_turns(game.planets(0), game.n_players)
    return turns


def owner_class(owner, player, turns):
    """Map absolute owner id (-1 neutral, 0..n-1 player) to canonical class 0..4."""
    owner = int(owner)
    if owner == -1:
        return 0
    if owner == player:
        return 1
    return 1 + int((turns[player] - turns[owner]) % 4)


def class_of_players(player, turns):
    """(n_players,) int64: canonical class (1..4) of each player id."""
    return np.array([owner_class(q, player, turns) for q in range(len(turns))], dtype=np.int64)


def owner_classes(owners, player, turns):
    """Vectorized `owner_class` over an array of owner ids (-1 = neutral)."""
    lookup = np.concatenate([[0], class_of_players(player, turns)])
    return lookup[np.asarray(owners).astype(np.int64) + 1]


def class_matrix(player, turns):
    """(n_players, 4) permutation matrix mapping player-indexed values to class-indexed values."""
    m = np.zeros((len(turns), N_PLAYER_CLASSES), dtype=np.float64)
    m[np.arange(len(turns)), class_of_players(player, turns) - 1] = 1.0
    return m


def per_class(values, player, turns):
    """(n_players,) -> (4,) ordered as [me, enemy+1, enemy+2, enemy+3]."""
    return np.asarray(values, dtype=np.float64) @ class_matrix(player, turns)


# -----------------------------------------------------------------------------
# Core token builders (shared by replays and live inference)
# -----------------------------------------------------------------------------

def current_features(state, player, turns):
    """(n, 16) float32 current-turn features per planet, rotated to `player`'s view:
    x, y, vx, vy, orbit_r, is_orbiting, is_comet, radius, production,
    log1p(ships)/8, comet_turns_left/40, owner_onehot(5).
    """
    planets = state["planets"]
    n = len(planets)
    k = turns[player]

    new_xy, _ = planet_end_positions(copy_state(state))
    x, y = rotate_quarter_turns(planets[:, P_X] - CENTER, planets[:, P_Y] - CENTER, k)
    vx, vy = rotate_quarter_turns(new_xy[:, 0] - planets[:, P_X], new_xy[:, 1] - planets[:, P_Y], k)
    is_comet = state["comet_len"] > 0
    start_r = np.hypot(state["initial_xy"][:, 0] - CENTER, state["initial_xy"][:, 1] - CENTER)
    is_orbit = ~is_comet & (np.nan_to_num(start_r, nan=np.inf) + planets[:, P_RADIUS] < ROTATION_RADIUS_LIMIT)
    turns_left = np.where(is_comet, state["comet_len"] - 1 - state["path_index"], 0)

    out = np.zeros((n, CURRENT_FEATS), dtype=np.float32)
    out[:, 0] = x / POSITION_SCALE
    out[:, 1] = y / POSITION_SCALE
    out[:, 2] = vx / VELOCITY_SCALE
    out[:, 3] = vy / VELOCITY_SCALE
    out[:, 4] = np.hypot(x, y) / POSITION_SCALE
    out[:, 5] = is_orbit
    out[:, 6] = is_comet
    out[:, 7] = planets[:, P_RADIUS] / RADIUS_SCALE
    out[:, 8] = planets[:, P_PROD] / PRODUCTION_SCALE
    out[:, 9] = np.log1p(planets[:, P_SHIPS]) / SHIP_SCALE
    out[:, 10] = turns_left / MAX_COMET_PATH
    out[np.arange(n), COL_OWNER_START + owner_classes(planets[:, P_OWNER], player, turns)] = 1.0
    return out


def forecast_features(incoming, proj_owner, proj_ships, player, turns):
    """(n, 130) float32 forecast features from one state's forecast arrays."""
    n = len(incoming)
    by_class = incoming @ class_matrix(player, turns)                            # (n, 13, 4)
    owner_onehot = np.eye(N_CLASSES)[owner_classes(proj_owner, player, turns)]   # (n, 13, 5)
    return np.concatenate([
        (np.log1p(by_class) / SHIP_SCALE).reshape(n, INCOMING_FEATS),
        owner_onehot.reshape(n, PROJ_OWNER_FEATS),
        np.log1p(proj_ships.astype(np.float64)) / SHIP_SCALE,
    ], axis=1).astype(np.float32)


def pack_planet_tokens(state, incoming, proj_owner, proj_ships, player, turns):
    """Assemble fixed-size planet arrays sorted by planet ID, zero-padded to 44 slots.

    Returns:
      planets  (44, 146) float32
      pmask    (44,) bool
      pids     (44,) int32  (-1 for padding)
    """
    feats = np.concatenate([
        current_features(state, player, turns),
        forecast_features(incoming, proj_owner, proj_ships, player, turns),
    ], axis=1)  # (n, 146)

    order = np.argsort(state["planets"][:, P_ID], kind="stable")
    n = len(order)
    if n > N_SLOTS:
        raise ValueError(f"{n} planets exceed N_SLOTS={N_SLOTS}")

    planets = np.zeros((N_SLOTS, PLANET_FEATS), dtype=np.float32)
    pmask = np.zeros(N_SLOTS, dtype=bool)
    pids = np.full(N_SLOTS, -1, dtype=np.int32)
    planets[:n] = feats[order]
    pmask[:n] = True
    pids[:n] = state["planets"][order, P_ID]
    return planets, pmask, pids


def build_global_token(planets, fleets, step, angular_velocity, n_players, fc_lost, fc_unresolved, player, turns):
    """Assemble the (20,) float32 global board summary for `player`."""
    owned = planets[:, P_OWNER] >= 0
    owner = planets[owned, P_OWNER].astype(np.int64)
    ships = np.bincount(owner, planets[owned, P_SHIPS], minlength=n_players)
    if len(fleets):
        ships = ships + np.bincount(fleets[:, F_OWNER].astype(np.int64), fleets[:, F_SHIPS], minlength=n_players)
    production = np.bincount(owner, planets[owned, P_PROD], minlength=n_players)
    upcoming = [s - step for s in COMET_SPAWN_STATES if s > step]

    g = np.zeros(GLOBAL_FEATS, dtype=np.float32)
    g[0] = step / STEP_SCALE
    g[1] = angular_velocity / ANGULAR_VELOCITY_SCALE
    g[2] = float(n_players == 4)
    g[3:7] = np.log1p(per_class(ships, player, turns)) / SHIP_SCALE
    g[7:11] = per_class(production, player, turns) / TOTAL_PRODUCTION_SCALE
    g[11] = min(upcoming[0], COMET_WAIT_SCALE) / COMET_WAIT_SCALE if upcoming else 1.0
    g[12:16] = np.log1p(per_class(fc_lost, player, turns)) / SHIP_SCALE
    g[16:20] = np.log1p(per_class(fc_unresolved, player, turns)) / SHIP_SCALE
    return g


# -----------------------------------------------------------------------------
# Replay and live-observation entry points
# -----------------------------------------------------------------------------

def planet_tokens(game, fc, t, player, state=None):
    """Build (planets [44, 146], pmask [44], pids [44]) from a Replay + precomputed forecast."""
    state = make_state(game, t) if state is None else state
    rows = slice(game._p[t], game._p[t + 1])
    return pack_planet_tokens(
        state,
        fc["fc_incoming"][rows],
        fc["fc_proj_owner"][rows],
        fc["fc_proj_ships"][rows],
        player,
        game_turns(game),
    )


def global_token(game, fc, t, player):
    """Build global token [20] from a Replay + precomputed forecast."""
    return build_global_token(
        game.planets(t),
        game.fleets(t),
        t,
        game.meta["angular_velocity"],
        game.n_players,
        fc["fc_lost"][t],
        fc["fc_unresolved"][t],
        player,
        game_turns(game),
    )


def obs_to_tokens(obs, n_players, turns=None):
    """Build encoder inputs directly from a live Kaggle observation dict.

    Pass `turns = start_turns(obs0["planets"], n_players)` cached on turn 0 for
    exact canonical rotation throughout the episode. If omitted on turn 0, it is
    computed automatically.
    """
    state = make_state_from_obs(obs)
    player = int(obs["player"] if isinstance(obs, dict) else obs.player)
    if turns is None:
        turns = start_turns(state["planets"], n_players)

    fc = forecast(state, n_players)
    planets, pmask, pids = pack_planet_tokens(
        state, fc["incoming"], fc["proj_owner"], fc["proj_ships"], player, turns
    )
    glob = build_global_token(
        state["planets"],
        state["fleets"],
        state["step"],
        state["angular_velocity"],
        n_players,
        fc["lost"],
        fc["unresolved"],
        player,
        turns,
    )
    return {"planets": planets, "pmask": pmask, "global": glob, "pids": pids}


def forecast_table(game, fc, t, player, planet_id):
    """Readable table of one planet's 13-bucket forecast from `player`'s view."""
    turns = game_turns(game)
    planets = game.planets(t)
    i = int(np.flatnonzero(planets[:, P_ID] == planet_id)[0])
    row = game._p[t] + i
    classes = class_of_players(player, turns)
    now = CLASS_NAMES[owner_class(planets[i, P_OWNER], player, turns)]
    lines = [
        f"planet {planet_id} at state {t}, seen by player {player}: {now}, {int(planets[i, P_SHIPS])} ships",
        f"{'turns':>7} | {'me':>5} {'en+1':>5} {'en+2':>5} {'en+3':>5} | {'owner':>8} {'ships':>6}",
    ]
    for b, (lo, hi) in enumerate(BUCKETS):
        arriving = np.zeros(N_PLAYER_CLASSES, dtype=np.int64)
        for q, c in enumerate(classes):
            arriving[c - 1] += fc["fc_incoming"][row, b, q]
        owner = CLASS_NAMES[owner_class(fc["fc_proj_owner"][row, b], player, turns)]
        span = f"{lo}" if lo == hi else f"{lo}-{hi}"
        lines.append(
            f"{span:>7} | "
            + " ".join(f"{a:5d}" for a in arriving)
            + f" | {owner:>8} {int(fc['fc_proj_ships'][row, b]):6d}"
        )
    return "\n".join(lines)
