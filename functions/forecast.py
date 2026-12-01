"""Per-planet incoming-ships forecast from fleets currently in flight.

Because fleets never change course, we roll the current state forward for
HORIZON = 50 turns with `sim.simulate_turn` (no new launches) and bin arrivals
into 13 time buckets: single turns 1..10, plus 11-15, 16-25, and 26-50.

Owners here are absolute player ids (-1 = neutral); `features.py` converts them
into relative owner classes from a given player's point of view.
"""

from pathlib import Path

import numpy as np

from functions.sim import F_OWNER, F_SHIPS, HIT_PLANET, P_ID, P_OWNER, P_PROD, P_SHIPS, simulate_turn

HORIZON = 50
BUCKETS = [
    (1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
    (6, 6), (7, 7), (8, 8), (9, 9), (10, 10),
    (11, 15), (16, 25), (26, 50),
]
N_BUCKETS = len(BUCKETS)

BUCKET_OF_TURN = np.full(HORIZON + 1, -1, dtype=np.int64)
for _b, (_lo, _hi) in enumerate(BUCKETS):
    BUCKET_OF_TURN[_lo : _hi + 1] = _b
BUCKET_END = [hi for _, hi in BUCKETS]


def forecast(state, n_players):
    """Roll fleets in flight forward HORIZON turns assuming no new launches.

    Returns a dict aligned to `state["planets"]` (n rows):
      incoming    (n, 13, n_players) int64  ships arriving per bucket and player
      proj_owner  (n, 13) int64             owner at the end of each bucket (-1 neutral)
      proj_ships  (n, 13) int64             garrison at the end of each bucket
      lost        (n_players,) int64        ships lost to sun, board edge, or expiring comet
      unresolved  (n_players,) int64        ships still flying after HORIZON turns
      events      list of (fleet_id, owner, ships, kind, planet_id, turns_ahead)
    """
    start = state["planets"]
    n = len(start)
    row_of = {int(pid): i for i, pid in enumerate(start[:, P_ID])}

    incoming = np.zeros((n, N_BUCKETS, n_players), dtype=np.int64)
    proj_owner = np.zeros((n, N_BUCKETS), dtype=np.int64)
    proj_ships = np.zeros((n, N_BUCKETS), dtype=np.int64)
    lost = np.zeros(n_players, dtype=np.int64)
    unresolved = np.zeros(n_players, dtype=np.int64)
    owner = start[:, P_OWNER].astype(np.int64)
    ships = start[:, P_SHIPS].astype(np.int64)
    events = []

    turns_done = 0
    for k in range(1, HORIZON + 1):
        if len(state["fleets"]) == 0:
            break
        state, turn_events = simulate_turn(state)
        turns_done = k

        on_board = set(state["planets"][:, P_ID].astype(int).tolist())
        for fleet_id, who, n_ships, kind, pid in turn_events:
            events.append((fleet_id, who, n_ships, kind, pid, k))
            if kind == HIT_PLANET and pid in on_board:
                incoming[row_of[pid], BUCKET_OF_TURN[k], who] += n_ships
            else:
                lost[who] += n_ships

        rows = [row_of[int(pid)] for pid in state["planets"][:, P_ID]]
        owner[rows] = state["planets"][:, P_OWNER]
        ships[rows] = state["planets"][:, P_SHIPS]

        b = BUCKET_OF_TURN[k]
        if k == BUCKET_END[b]:
            proj_owner[:, b] = owner
            proj_ships[:, b] = ships

    for f in state["fleets"]:
        unresolved[int(f[F_OWNER])] += int(f[F_SHIPS])

    # After all fleets have landed, ownership stays fixed and owned planets just produce.
    for b, end in enumerate(BUCKET_END):
        if end > turns_done:
            proj_owner[:, b], proj_ships[:, b] = coast(state, row_of, owner, ships, end - turns_done)

    return {
        "incoming": incoming,
        "proj_owner": proj_owner,
        "proj_ships": proj_ships,
        "lost": lost,
        "unresolved": unresolved,
        "events": events,
    }


def coast(state, row_of, owner, ships, turns):
    """Advance garrisons by `turns` of pure production (no fleets in flight)."""
    owner, ships = owner.copy(), ships.copy()
    planets = state["planets"]
    for i in range(len(planets)):
        row = row_of[int(planets[i, P_ID])]
        if owner[row] == -1:
            continue
        producing = turns
        if state["comet_len"][i] > 0:
            producing = min(turns, state["comet_len"][i] - 1 - state["path_index"][i])
        ships[row] += int(planets[i, P_PROD]) * producing
    return owner, ships


def forecast_path(replay_root, game_file):
    """Map replay_memory/games/000/g0000042.npz -> replay_memory/forecast/000/g0000042.npz."""
    game_file = Path(game_file)
    return Path(replay_root) / "forecast" / game_file.parent.name / game_file.name


def load_forecast(path):
    """Load precomputed forecast arrays saved by `precompute.py` as a dict."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}

