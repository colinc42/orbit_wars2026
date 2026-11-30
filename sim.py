"""Exact single-turn Orbit Wars simulator on NumPy arrays.

`simulate_turn(state, moves)` matches the official Kaggle engine
(`kaggle_environments/envs/orbit_wars/orbit_wars.py`) step for step, so
recorded games can be replayed, fleets in flight can be rolled forward for
forecasts, and targeting shots can be verified against the true rules.

State dict layout (n planets, m fleets):
  planets          (n, 7) float64          [id, owner, x, y, radius, ships, production]
  fleets           (m, 7) float64          [id, owner, x, y, angle, from_planet_id, ships]
  step             int                     engine step for the next turn (= state index t)
  angular_velocity float                   radians per turn
  next_fleet_id    int                     id assigned to the next launched fleet
  initial_xy       (n, 2) float64          starting (x, y) of each base planet (NaN for comets)
  comet_path       (n, 40, 2) float64      comet path points (NaN-padded; all NaN for planets)
  comet_len        (n,) int64              number of points on path (0 = not a comet)
  path_index       (n,) int64              comet's current index on its path

Orbit timing quirk from the engine:
  At state 0, planets sit at initial_xy. Turn 0 runs with step = 0, so planets
  do not move during turn 0 (state 1 has the same positions as state 0). For
  state s >= 1, an orbiting planet sits at initial_angle + w * (s - 1).
"""

import math

import numpy as np
from numba import njit

# Board and rules (matching the official engine)
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0   # orbit radius + planet radius below this => orbits the sun
MAX_SHIP_SPEED = 6.0
LAUNCH_CLEARANCE = 0.1         # fleets spawn this far outside their source planet's surface
MAX_COMET_PATH = 40            # engine comet paths have 5..40 points

# Column indices for planet and fleet arrays
P_ID, P_OWNER, P_X, P_Y, P_RADIUS, P_SHIPS, P_PROD = range(7)
F_ID, F_OWNER, F_X, F_Y, F_ANGLE, F_FROM, F_SHIPS = range(7)

# Fleet removal event kinds and internal fate codes
HIT_PLANET, HIT_SUN, LEFT_BOARD = "planet", "sun", "edge"
STILL_FLYING, HIT_SUN_CODE, LEFT_BOARD_CODE = -1, -2, -3

ROW_ALIGNED = ("planets", "initial_xy", "comet_path", "comet_len", "path_index")


# -----------------------------------------------------------------------------
# Geometry & fleet movement (compiled with Numba; set NUMBA_DISABLE_JIT=1 to debug)
# -----------------------------------------------------------------------------

@njit(cache=True)
def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


@njit(cache=True)
def point_to_segment_distance(p, v, w):
    """Minimum distance from point p to line segment v-w."""
    l2 = (v[0] - w[0]) ** 2 + (v[1] - w[1]) ** 2
    if l2 == 0.0:
        return distance(p, v)
    t = max(0.0, min(1.0, ((p[0] - v[0]) * (w[0] - v[0]) + (p[1] - v[1]) * (w[1] - v[1])) / l2))
    projection = (v[0] + t * (w[0] - v[0]), v[1] + t * (w[1] - v[1]))
    return distance(p, projection)


@njit(cache=True)
def swept_pair_hit(A, B, P0, P1, r):
    """True iff a fleet moving A->B and a planet moving P0->P1 come within r
    of each other for some t in [0, 1] (linear chord approximation)."""
    d0x, d0y = A[0] - P0[0], A[1] - P0[1]
    dvx = (B[0] - A[0]) - (P1[0] - P0[0])
    dvy = (B[1] - A[1]) - (P1[1] - P0[1])
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return t2 >= 0.0 and t1 <= 1.0


@njit(cache=True)
def fleet_speed(ships):
    """Board units per turn: 1.0 for 1 ship, rising to MAX_SHIP_SPEED at 1000+ ships."""
    if ships <= 1:
        return 1.0
    speed = 1.0 + (MAX_SHIP_SPEED - 1.0) * (math.log(ships) / math.log(1000.0)) ** 1.5
    return min(speed, MAX_SHIP_SPEED)


# -----------------------------------------------------------------------------
# State construction helpers
# -----------------------------------------------------------------------------

def _obs_get(obs, key, default=None):
    return obs.get(key, default) if hasattr(obs, "get") else getattr(obs, key, default)


def make_state(game, t):
    """Build a simulator state dict from state t of a `Replay`."""
    planets = game.planets(t)  # (n, 7)
    n = len(planets)
    a = game.arrays

    start = getattr(game, "_start_xy", None)
    if start is None:
        start = game._start_xy = {int(p[P_ID]): (p[P_X], p[P_Y]) for p in game.planets(0)}

    initial_xy = np.full((n, 2), np.nan)
    is_comet_slice = a["planet_is_comet"][game._p[t] : game._p[t + 1]]
    for i, pid in enumerate(planets[:, P_ID].astype(int)):
        if pid in start and not is_comet_slice[i]:
            initial_xy[i] = start[pid]

    comet_path = np.full((n, MAX_COMET_PATH, 2), np.nan)
    comet_len = np.zeros(n, dtype=np.int64)
    path_index = np.zeros(n, dtype=np.int64)
    row_of = {int(pid): i for i, pid in enumerate(planets[:, P_ID])}
    for g, first in enumerate(a["comet_first_step"]):
        length = int(a["comet_path_len"][g])
        if not first <= t < first + length:
            continue
        for k, pid in enumerate(a["comet_ids"][g]):
            i = row_of.get(int(pid))
            if i is None:
                continue
            comet_path[i, :length] = a["comet_paths"][g, k, :length]
            comet_len[i] = length
            path_index[i] = t - first

    next_fleet_id = int(np.sum(a["action_valid"][: game.action_rows(t).start]))
    return {
        "planets": planets,
        "fleets": game.fleets(t),
        "step": t,
        "angular_velocity": float(game.meta["angular_velocity"]),
        "next_fleet_id": next_fleet_id,
        "initial_xy": initial_xy,
        "comet_path": comet_path,
        "comet_len": comet_len,
        "path_index": path_index,
    }


def make_state_from_obs(obs):
    """Build a simulator state dict directly from a live Kaggle observation dict."""
    raw_planets = _obs_get(obs, "planets", []) or []
    raw_fleets = _obs_get(obs, "fleets", []) or []
    planets = np.asarray(raw_planets, dtype=np.float64).reshape(-1, 7).copy()  # (n, 7)
    fleets = np.asarray(raw_fleets, dtype=np.float64).reshape(-1, 7).copy()    # (m, 7)
    step = int(_obs_get(obs, "step", 0) or 0)
    w = float(_obs_get(obs, "angular_velocity", 0.0) or 0.0)
    n = len(planets)

    comet_path = np.full((n, MAX_COMET_PATH, 2), np.nan)
    comet_len = np.zeros(n, dtype=np.int64)
    path_index = np.zeros(n, dtype=np.int64)
    row_of = {int(pid): i for i, pid in enumerate(planets[:, P_ID])}
    comet_ids = set(_obs_get(obs, "comet_planet_ids", []) or [])

    for group in _obs_get(obs, "comets", []) or []:
        idx = int(group["path_index"])
        for pid, path in zip(group["planet_ids"], group["paths"]):
            comet_ids.add(int(pid))
            i = row_of.get(int(pid))
            if i is None:
                continue
            length = len(path)
            comet_path[i, :length] = path
            comet_len[i] = length
            path_index[i] = idx

    # Use obs["initial_planets"] when present; otherwise unwind orbital rotation analytically.
    init_lookup = {
        int(p[P_ID]): (float(p[P_X]), float(p[P_Y]))
        for p in (_obs_get(obs, "initial_planets", []) or [])
    }
    initial_xy = np.full((n, 2), np.nan)
    unwind = w * max(step - 1, 0)
    for i in range(n):
        pid = int(planets[i, P_ID])
        if pid in comet_ids or comet_len[i] > 0:
            continue
        if pid in init_lookup:
            initial_xy[i] = init_lookup[pid]
        else:
            dx, dy = planets[i, P_X] - CENTER, planets[i, P_Y] - CENTER
            r = math.hypot(dx, dy)
            if r + planets[i, P_RADIUS] < ROTATION_RADIUS_LIMIT and unwind != 0.0:
                ang = math.atan2(dy, dx) - unwind
                initial_xy[i] = (CENTER + r * math.cos(ang), CENTER + r * math.sin(ang))
            else:
                initial_xy[i] = (planets[i, P_X], planets[i, P_Y])

    default_next_fid = int(fleets[:, F_ID].max()) + 1 if len(fleets) else 0
    next_fleet_id = int(_obs_get(obs, "next_fleet_id", default_next_fid) or default_next_fid)
    return {
        "planets": planets,
        "fleets": fleets,
        "step": step,
        "angular_velocity": w,
        "next_fleet_id": next_fleet_id,
        "initial_xy": initial_xy,
        "comet_path": comet_path,
        "comet_len": comet_len,
        "path_index": path_index,
    }


def copy_state(state):
    """Deep copy of array fields so `simulate_turn` never mutates its input."""
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}


def keep_planet_rows(state, keep):
    """Filter every row-aligned planet array in place using bool mask `keep` (n,)."""
    for key in ROW_ALIGNED:
        state[key] = state[key][keep]


def expired_comets(state):
    """(n,) bool: comets whose path_index has moved past the last point of their path."""
    return (state["comet_len"] > 0) & (state["path_index"] >= state["comet_len"])


# -----------------------------------------------------------------------------
# Turn sub-steps (in exact engine order)
# -----------------------------------------------------------------------------

def launch_fleets(state, moves):
    """Step 1. Convert player orders into new fleets (mutates `state` in place).

    moves: list over players of [[planet_id, angle, ships], ...], or None.
    Returns list of created fleet ids (-1 if an order was ignored).
    """
    planets = state["planets"]
    new_fleets, launched = [], []
    for player, action in enumerate(moves or []):
        if not action or not isinstance(action, list):
            continue
        for move in action:
            if len(move) != 3:
                continue
            from_id, angle, ships = move
            ships = int(ships)
            rows = np.flatnonzero(planets[:, P_ID] == from_id)
            valid = len(rows) == 1 and planets[rows[0], P_OWNER] == player and 0 < ships <= planets[rows[0], P_SHIPS]
            if not valid:
                launched.append(-1)
                continue
            p = planets[rows[0]]
            p[P_SHIPS] -= ships
            x = p[P_X] + math.cos(angle) * (p[P_RADIUS] + LAUNCH_CLEARANCE)
            y = p[P_Y] + math.sin(angle) * (p[P_RADIUS] + LAUNCH_CLEARANCE)
            new_fleets.append([state["next_fleet_id"], player, x, y, angle, from_id, ships])
            launched.append(state["next_fleet_id"])
            state["next_fleet_id"] += 1
    if new_fleets:
        state["fleets"] = np.concatenate([state["fleets"], np.array(new_fleets, dtype=np.float64)])
    return launched


def produce(planets):
    """Step 2. Owned planets gain their production in place (neutrals do not)."""
    owned = planets[:, P_OWNER] != -1
    planets[owned, P_SHIPS] += planets[owned, P_PROD]


def planet_end_positions(state):
    """Step 3. Compute end-of-turn (x, y) for every planet.

    Returns (new_xy (n, 2), check (n,) bool). Advances comets' path_index in place.
    """
    planets = state["planets"]
    n = len(planets)
    new_xy = planets[:, P_X : P_Y + 1].copy()
    check = np.ones(n, dtype=bool)
    w, step = state["angular_velocity"], state["step"]

    for i in range(n):
        if state["comet_len"][i] > 0:
            state["path_index"][i] += 1
            idx = state["path_index"][i]
            if idx < state["comet_len"][i]:
                new_xy[i] = state["comet_path"][i, idx]
                check[i] = planets[i, P_X] >= 0   # off-board placeholder => first placement
            continue
        dx = state["initial_xy"][i, 0] - CENTER
        dy = state["initial_xy"][i, 1] - CENTER
        r = math.sqrt(dx * dx + dy * dy)
        if r + planets[i, P_RADIUS] < ROTATION_RADIUS_LIMIT:
            angle = math.atan2(dy, dx) + w * step
            new_xy[i] = (CENTER + r * math.cos(angle), CENTER + r * math.sin(angle))
    return new_xy, check


@njit(cache=True)
def move_fleets(fleets, planets, new_xy, check):
    """Step 4. Advance fleets one turn in place and return fate (m,) int64:
    hit planet row (>= 0), HIT_SUN_CODE, LEFT_BOARD_CODE, or STILL_FLYING.
    """
    fate = np.full(len(fleets), STILL_FLYING, dtype=np.int64)
    for f in range(len(fleets)):
        angle, ships = fleets[f, F_ANGLE], fleets[f, F_SHIPS]
        speed = fleet_speed(ships)
        old_pos = (fleets[f, F_X], fleets[f, F_Y])
        fleets[f, F_X] += math.cos(angle) * speed
        fleets[f, F_Y] += math.sin(angle) * speed
        new_pos = (fleets[f, F_X], fleets[f, F_Y])

        # Planets first, in list order: first hit wins.
        for i in range(len(planets)):
            if not check[i]:
                continue
            p_old = (planets[i, P_X], planets[i, P_Y])
            if swept_pair_hit(old_pos, new_pos, p_old, new_xy[i], planets[i, P_RADIUS]):
                fate[f] = i
                break
        if fate[f] != STILL_FLYING:
            continue

        if not (0.0 <= new_pos[0] <= BOARD_SIZE and 0.0 <= new_pos[1] <= BOARD_SIZE):
            fate[f] = LEFT_BOARD_CODE
        elif point_to_segment_distance((CENTER, CENTER), old_pos, new_pos) < SUN_RADIUS:
            fate[f] = HIT_SUN_CODE
    return fate


def combat(garrison_owner, garrison_ships, arriving):
    """Step 6 for one planet. Returns (new_owner, new_ships) after combat.

    arriving: dict {owner: ships}. Top force minus second-largest survives (a tie
    cancels all arriving ships). A same-owner survivor reinforces; otherwise it
    subtracts from the garrison and flips ownership only if garrison goes < 0.
    """
    ranked = sorted(arriving.items(), key=lambda item: item[1], reverse=True)
    top_owner, top_ships = ranked[0]
    if len(ranked) > 1:
        survivor_ships = top_ships - ranked[1][1]
        survivor_owner = top_owner if survivor_ships > 0 else -1
    else:
        survivor_owner, survivor_ships = top_owner, top_ships

    if survivor_ships > 0:
        if garrison_owner == survivor_owner:
            garrison_ships += survivor_ships
        else:
            garrison_ships -= survivor_ships
            if garrison_ships < 0:
                garrison_owner, garrison_ships = survivor_owner, abs(garrison_ships)
    return garrison_owner, garrison_ships


# -----------------------------------------------------------------------------
# Full turn
# -----------------------------------------------------------------------------

def simulate_turn(state, moves=None):
    """Simulate one turn without modifying `state`.

    Returns (new_state, events):
      new_state["launched"]: list of fleet ids for each order (-1 if ignored)
      events: [(fleet_id, owner, ships, kind, planet_id_or_-1), ...]
    Note: new comet spawns and game termination are not simulated.
    """
    state = copy_state(state)

    # 0. Drop already-expired comets before launches.
    keep_planet_rows(state, ~expired_comets(state))

    # 1. Launch new fleets.
    state["launched"] = launch_fleets(state, moves)
    planets, fleets = state["planets"], state["fleets"]

    # 2. Production.
    produce(planets)

    # 3. End-of-turn planet positions.
    new_xy, check = planet_end_positions(state)

    # 4. Fleet movement & swept-pair collisions.
    fate = move_fleets(fleets, planets, new_xy, check)
    events = []
    arrivals = {}
    for f, where in enumerate(fate):
        if where == STILL_FLYING:
            continue
        fid, owner, ships = int(fleets[f, F_ID]), int(fleets[f, F_OWNER]), int(fleets[f, F_SHIPS])
        if where >= 0:
            pid = int(planets[where, P_ID])
            events.append((fid, owner, ships, HIT_PLANET, pid))
            by_owner = arrivals.setdefault(pid, {})
            by_owner[owner] = by_owner.get(owner, 0) + ships
        else:
            events.append((fid, owner, ships, HIT_SUN if where == HIT_SUN_CODE else LEFT_BOARD, -1))

    # 5. Apply planet movement, remove expired comets and resolved fleets.
    planets[:, P_X : P_Y + 1] = new_xy
    keep_planet_rows(state, ~expired_comets(state))
    state["fleets"] = fleets[fate == STILL_FLYING]
    planets = state["planets"]

    # 6. Combat at every surviving planet with arrivals.
    for i in range(len(planets)):
        pid = int(planets[i, P_ID])
        if pid in arrivals:
            owner, ships = combat(int(planets[i, P_OWNER]), int(planets[i, P_SHIPS]), arrivals[pid])
            planets[i, P_OWNER], planets[i, P_SHIPS] = owner, ships

    state["step"] += 1
    return state, events
