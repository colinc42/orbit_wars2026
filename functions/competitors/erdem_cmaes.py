# ORBIT WARS SUBMISSION - agent9x (engine-exact physics, step=10, adaptif zaman-butcesi)
# Adaptif guard: tur<=~1.6s(+pay<2s), overage havuzunda 8s rezerv -> ASLA timeout DQ.

"""newbot.core — engine-exact core (ported from the scratch prototype, Phase 0).

Source: the prototype's engine-exact functions (swept collision, +0.1 offset).
Modifications:
  - generate_swarm: fire_turn scan over 5 turns, step_size = surplus/10, small-to-large greedy
This module still uses a global DB (Phase 0 fidelity); refactor to instances in Phase 1.
"""
import math
from functools import lru_cache
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

DB_PLANETS = {}
DB_COMETS = {}
DB_FLEETS = {}
ACTIVE_OPERATIONS = {}
OP_COUNTER = 0

# Tier 1.1b: per-turn intercept cache. Key is (src, tgt, fire_turn, speed).
# Output depends ONLY on these 4 (ships matter only via speed) -> bit-identical.
# Cleared inside update_master_database at the start of every act() (timeline is rebuilt).
_INTERCEPT_CACHE = {}

# Tier 1.1c: precompute positions into a flat tuple dict at the start of each turn.
# Kills the millions of dict.get + ['x']/['y'] lookups in _intercept_impl's inner loop.
# List order matches DB_PLANETS.items() -> first-hit break stays bit-identical.
_PLANET_LIST = []   # [(p_id, {step: (x, y)}, radius), ...]
_COMET_LIST = []    # [(c_id, {step: (x, y)}, radius), ...]

# ===== get_fleet_speed (karalama.py:41-48) =====
@lru_cache(maxsize=4096)  # Tier 1.1a: pure function, ships->speed; safe across turns
def get_fleet_speed(num_ships):
    # 1 ship or fewer always flies at minimum speed
    if num_ships <= 1:
        return 1.0

    speed = 1.0 + 5 * (math.log(num_ships) / math.log(1000)) ** 1.5
    # cap speed at max_speed (6.0) for fleets above 1000 ships
    return min(6.0, speed)


# ===== _constants (karalama.py:1263-1266) =====
_BOARD_SIZE = 100.0
_CENTER = 50.0
_SUN_RADIUS = 10.0
_SURFACE_EPS = 0.1  # motorun process_moves'taki (planet_radius + 0.1) offseti


# ===== _swept_pair_hit (karalama.py:1269-1290) =====
def _swept_pair_hit(A, B, P0, P1, r):
    """
    Engine: exact copy of swept_pair_hit.
    True iff filonun A→B segmenti ile gezegenin P0→P1 segmenti,
    intersects within distance r for t in [0,1].
    A, B, P0, P1 are (x, y) tuples.
    """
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


# ===== _point_to_segment_distance (karalama.py:1293-1305) =====
def _point_to_segment_distance(p, v, w):
    """
    Engine: exact copy of point_to_segment_distance.
    Shortest distance from point p to segment v-w.
    Used for the sun check.
    """
    l2 = (v[0] - w[0]) ** 2 + (v[1] - w[1]) ** 2
    if l2 == 0.0:
        return math.hypot(p[0] - v[0], p[1] - v[1])
    t = max(0.0, min(1.0, ((p[0] - v[0]) * (w[0] - v[0]) + (p[1] - v[1]) * (w[1] - v[1])) / l2))
    px = v[0] + t * (w[0] - v[0])
    py = v[1] + t * (w[1] - v[1])
    return math.hypot(p[0] - px, p[1] - py)


# ===== _comet_pos_at (karalama.py:1308-1313) =====
def _comet_pos_at(c_data, step):
    """Comet position at the observed step (path ground truth). None if absent."""
    p_idx = step - c_data['spawn_step']
    if 0 <= p_idx < len(c_data['path']):
        return c_data['path'][p_idx]
    return None


# ===== resolve_combat (karalama.py:1316-1365) =====
def resolve_combat(garrison_owner, garrison_ships, arriving_fleets):
    if not arriving_fleets:
        return garrison_owner, garrison_ships

    # 1. Group arriving fleets by owner
    attackers = {}
    for f in arriving_fleets:
        owner = f['owner']
        attackers[owner] = attackers.get(owner, 0) + f['ships']

    # 2. BATTLE ROYALE LOOP: fight until only 1 or 0 attacking armies remain!
    while len(attackers) > 1:
        # Sort armies by size
        sorted_attackers = sorted(attackers.items(), key=lambda x: x[1], reverse=True)
        top_owner, top_ships = sorted_attackers[0]
        second_owner, second_ships = sorted_attackers[1]

        # The two largest armies fight
        if top_ships == second_ships:
            # On a tie both are destroyed
            del attackers[top_owner]
            del attackers[second_owner]
        else:
            # The difference survives, the runner-up is destroyed
            attackers[top_owner] = top_ships - second_ships
            del attackers[second_owner]

    # 3. Determine the surviving attacking army
    surviving_owner = None
    surviving_ships = 0
    if len(attackers) == 1:
        surviving_owner, surviving_ships = list(attackers.items())[0]

    # If no attacker remains (they all wiped each other out)
    if surviving_ships == 0:
        return garrison_owner, garrison_ships

    # 4. The last surviving army fights the planet's own garrison
    if surviving_owner == garrison_owner:
        garrison_ships += surviving_ships
    else:
        if surviving_ships > garrison_ships:
            # If the attackers exceed the garrison, the planet changes hands
            garrison_owner = surviving_owner
            garrison_ships = surviving_ships - garrison_ships
        else:
            # Otherwise damage is subtracted from the garrison (a tie leaves 0, owner unchanged)
            garrison_ships -= surviving_ships

    return garrison_owner, garrison_ships


# ===== update_master_database (karalama.py:1757-2002) =====
def update_master_database(obs, current_step, angular_velocity, initial_planets):
    global DB_PLANETS, DB_COMETS, DB_FLEETS

    _INTERCEPT_CACHE.clear()  # Tier 1.1b: timeline is being rebuilt, old cache is invalid

    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw_planets = obs.get("planets", []) if isinstance(obs, dict) else obs.planets
    raw_fleets = obs.get("fleets", []) if isinstance(obs, dict) else obs.fleets
    raw_comets = obs.get("comets", []) if isinstance(obs, dict) else obs.comets
    comet_ids = obs.get("comet_planet_ids", []) if isinstance(obs, dict) else obs.comet_planet_ids

    # GAME-START SETUP (static data). `not DB_PLANETS`: also inits at step>0 for
    # isolated-turn forecasts (dataset builder). In a normal game step 0 does the first init.
    if current_step == 0 or not DB_PLANETS:
        DB_PLANETS = {}
        DB_COMETS = {}
        DB_FLEETS = {}
        for p in initial_planets.values():
            if p.id not in comet_ids:
                dist_from_sun = math.sqrt((p.x - 50) ** 2 + (p.y - 50) ** 2)
                is_moving = (dist_from_sun + p.radius < 50)
                DB_PLANETS[p.id] = {
                    'radius': p.radius, 'production': p.production,
                    'is_moving': is_moving, 'orbit_radius': dist_from_sun, 'timeline': {}
                }

    # KUYRUKLUYILDIZ KAYITLARI
    for group in raw_comets:
        g_ids = group.get("planet_ids", []) if isinstance(group, dict) else group.planet_ids
        g_paths = group.get("paths", []) if isinstance(group, dict) else group.paths
        g_index = group.get("path_index", 0) if isinstance(group, dict) else group.path_index
        for i, c_id in enumerate(g_ids):
            if c_id not in DB_COMETS:
                DB_COMETS[c_id] = {
                    'radius': 1.0, 'production': 1, 'path': g_paths[i],
                    'spawn_step': current_step - g_index, 'timeline': {}
                }

    # UPDATE THE CURRENT STATE (GROUND TRUTH)
    for raw_p in raw_planets:
        p = Planet(*raw_p)
        if p.id in DB_PLANETS:
            # 1. Write the current known truth
            if current_step not in DB_PLANETS[p.id]['timeline']:
                DB_PLANETS[p.id]['timeline'][current_step] = {}

            DB_PLANETS[p.id]['timeline'][current_step]['owner'] = p.owner
            DB_PLANETS[p.id]['timeline'][current_step]['garrison'] = p.ships
            DB_PLANETS[p.id]['timeline'][current_step]['x'] = p.x
            DB_PLANETS[p.id]['timeline'][current_step]['y'] = p.y

            # 2. Compute the next 25 turns FROM THE CURRENT TRUE POSITION!
            if DB_PLANETS[p.id]['is_moving']:
                curr_angle = math.atan2(p.y - 50, p.x - 50)
                orbit_rad = DB_PLANETS[p.id]['orbit_radius']
                for t_offset in range(1, 26):
                    fut_step = current_step + t_offset
                    if fut_step > 500: break
                    fut_angle = curr_angle + (t_offset * angular_velocity)

                    if fut_step not in DB_PLANETS[p.id]['timeline']:
                        DB_PLANETS[p.id]['timeline'][fut_step] = {}
                    DB_PLANETS[p.id]['timeline'][fut_step]['x'] = 50 + orbit_rad * math.cos(fut_angle)
                    DB_PLANETS[p.id]['timeline'][fut_step]['y'] = 50 + orbit_rad * math.sin(fut_angle)
            else:
                for t_offset in range(1, 26):
                    fut_step = current_step + t_offset
                    if fut_step > 500: break
                    if fut_step not in DB_PLANETS[p.id]['timeline']:
                        DB_PLANETS[p.id]['timeline'][fut_step] = {}
                    DB_PLANETS[p.id]['timeline'][fut_step]['x'] = p.x
                    DB_PLANETS[p.id]['timeline'][fut_step]['y'] = p.y

        elif p.id in DB_COMETS:
            # For comets (unchanged)
            c_data = DB_COMETS[p.id]
            p_idx = current_step - c_data['spawn_step']
            if 0 <= p_idx < len(c_data['path']):
                x, y = c_data['path'][p_idx]
                c_data['timeline'][current_step] = {
                    'x': x, 'y': y, 'path_index': p_idx, 'owner': p.owner, 'garrison': p.ships
                }

    # SCAN FLYING FLEETS (RAYCASTING) — exact engine swept-pair semantics
    DB_FLEETS = {}
    arrival_events = {}

    for f in raw_fleets:
        f_id, f_owner, f_x, f_y, f_angle, f_from, f_ships = f
        speed = min(6.0, 1.0 + 5.0 * (math.log(f_ships) / math.log(1000)) ** 1.5)
        cos_a, sin_a = math.cos(f_angle), math.sin(f_angle)

        fleet_data = {
            'owner': f_owner, 'x': f_x, 'y': f_y, 'angle': f_angle,
            'source_id': f_from, 'ships': f_ships, 'speed': speed, 'target_id': None, 'arrival_turn': None
        }

        curr_x, curr_y = f_x, f_y
        hit_detected = False

        for transition_step in range(current_step, current_step + 25):
            target_obs_step = transition_step + 1
            if target_obs_step > 500: break

            next_x = curr_x + speed * cos_a
            next_y = curr_y + speed * sin_a
            f_old = (curr_x, curr_y)
            f_new = (next_x, next_y)

            # --- 1. Planet collision (engine order: break on first hit) ---
            for p_id, p_data in DB_PLANETS.items():
                p_old_d = p_data['timeline'].get(transition_step)
                p_new_d = p_data['timeline'].get(target_obs_step)
                if p_old_d is None or p_new_d is None:
                    continue
                p_old = (p_old_d['x'], p_old_d['y'])
                p_new = (p_new_d['x'], p_new_d['y'])
                if _swept_pair_hit(f_old, f_new, p_old, p_new, p_data['radius']):
                    fleet_data['target_id'] = p_id
                    fleet_data['arrival_turn'] = target_obs_step
                    if p_id not in arrival_events: arrival_events[p_id] = {}
                    if target_obs_step not in arrival_events[p_id]: arrival_events[p_id][target_obs_step] = []
                    arrival_events[p_id][target_obs_step].append(fleet_data)
                    hit_detected = True
                    break
            if hit_detected: break

            # --- 2. Comet collision (path ground truth) ---
            for c_id, c_data in DB_COMETS.items():
                c_old = _comet_pos_at(c_data, transition_step)
                c_new = _comet_pos_at(c_data, target_obs_step)
                if c_old is None or c_new is None:
                    continue
                if _swept_pair_hit(f_old, f_new, c_old, c_new, c_data['radius']):
                    fleet_data['target_id'] = c_id
                    fleet_data['arrival_turn'] = target_obs_step
                    if c_id not in arrival_events: arrival_events[c_id] = {}
                    if target_obs_step not in arrival_events[c_id]: arrival_events[c_id][target_obs_step] = []
                    arrival_events[c_id][target_obs_step].append(fleet_data)
                    hit_detected = True
                    break
            if hit_detected: break

            # --- 3. Out of bounds (engine order) ---
            if not (0.0 <= next_x <= _BOARD_SIZE and 0.0 <= next_y <= _BOARD_SIZE):
                break

            # --- 4. Sun obstruction (engine: point_to_segment_distance) ---
            if _point_to_segment_distance((_CENTER, _CENTER), f_old, f_new) < _SUN_RADIUS:
                break

            curr_x, curr_y = next_x, next_y

        DB_FLEETS[f_id] = fleet_data

    # TIMELINE (FUTURE SIMULATION AND COST COMPUTATION)
    for p_id, p_data in DB_PLANETS.items():
        curr_owner = p_data['timeline'][current_step]['owner']
        curr_ships = p_data['timeline'][current_step]['garrison']
        max_sim_step = min(501, current_step + 26) - 1

        # --- FORWARD: derive ownership and garrison ---
        for sim_step in range(current_step + 1, max_sim_step + 1):
            if curr_owner != -1: curr_ships += p_data['production']
            if p_id in arrival_events and sim_step in arrival_events[p_id]:
                curr_owner, curr_ships = resolve_combat(curr_owner, curr_ships, arrival_events[p_id][sim_step])
            p_data['timeline'][sim_step]['owner'] = curr_owner
            p_data['timeline'][sim_step]['garrison'] = int(curr_ships)

        # ----------------------------------------------------------------------
        # --- DIRECT SURPLUS COMPUTATION FOR THE CURRENT TURN (CURRENT_STEP) ---
        p_data['timeline'][current_step]['surplus'] = 0
        p_data['timeline'][current_step]['cost_to_take'] = 0

        # If the planet is ours right now, compute how many ships we can withdraw despite future attacks
        if p_data['timeline'][current_step]['owner'] == player:
            low_ext = 0
            high_ext = p_data['timeline'][current_step]['garrison']
            best_ext = 0

            # Optimization: only simulate up to the last turn that has an incoming attack
            last_attack_turn = current_step
            if p_id in arrival_events:
                for ev_t in arrival_events[p_id].keys():
                    if current_step < ev_t <= max_sim_step:
                        last_attack_turn = max(last_attack_turn, ev_t)

            while low_ext <= high_ext:
                mid_ext = (low_ext + high_ext) // 2
                temp_owner = player
                temp_ships = p_data['timeline'][current_step]['garrison'] - mid_ext
                survived = True

                for sim_step in range(current_step + 1, last_attack_turn + 1):
                    if temp_owner != -1:
                        temp_ships += p_data['production']
                    if p_id in arrival_events and sim_step in arrival_events[p_id]:
                        temp_owner, temp_ships = resolve_combat(temp_owner, temp_ships, arrival_events[p_id][sim_step])

                    if temp_owner != player:
                        survived = False
                        break

                if survived:
                    best_ext = mid_ext
                    low_ext = mid_ext + 1
                else:
                    high_ext = mid_ext - 1

            p_data['timeline'][current_step]['surplus'] = int(best_ext)

        # --- SIMULATION-BASED COST COMPUTATION (FORWARD-SIM BINARY SEARCH) ---
        for t in range(current_step + 1, max_sim_step + 1):
            # KEY 2: value computation (ships it will produce until game end)
            value = (500 - t) * p_data['production']

            # Step 2: if it's not ours, binary-search with simulation for the minimum ships needed
            low = -2000  # negative to support surplus computation
            high = 2000  # safe upper bound (more than the max ships in a game)
            best_ships = 9999

            while low <= high:
                mid = (low + high) // 2

                # Test our virtual fleet (or a negative withdrawal amount)
                if simulate_capture_forward(p_id, p_data, arrival_events, t, max_sim_step, player, mid):
                    best_ships = mid
                    high = mid - 1
                else:
                    low = mid + 1

            p_data['timeline'][t]['cost_to_take'] = max(0, int(best_ships))
            p_data['timeline'][t]['surplus'] = abs(min(0, int(best_ships)))
            p_data['timeline'][t]['value'] = int(value) - p_data['timeline'][t]['cost_to_take']

    for c_id, c_data in DB_COMETS.items():
        if current_step not in c_data['timeline']: continue
        curr_owner = c_data['timeline'][current_step]['owner']
        curr_ships = c_data['timeline'][current_step]['garrison']
        for sim_step in range(current_step + 1, min(501, current_step + 26)):
            p_idx = sim_step - c_data['spawn_step']
            if p_idx >= len(c_data['path']): break
            if curr_owner != -1: curr_ships += c_data['production']
            if c_id in arrival_events and sim_step in arrival_events[c_id]:
                curr_owner, curr_ships = resolve_combat(curr_owner, curr_ships, arrival_events[c_id][sim_step])
            x, y = c_data['path'][p_idx]
            c_data['timeline'][sim_step] = {
                'x': x, 'y': y, 'path_index': p_idx, 'owner': curr_owner, 'garrison': int(curr_ships)
            }

    # --- Tier 1.1c: precompute position lists (for obstruction scanning) ---
    global _PLANET_LIST, _COMET_LIST
    _PLANET_LIST = []
    for p_id, p_data in DB_PLANETS.items():
        pos = {s: (d['x'], d['y']) for s, d in p_data['timeline'].items() if 'x' in d}
        _PLANET_LIST.append((p_id, pos, p_data['radius']))
    _COMET_LIST = []
    for c_id, c_data in DB_COMETS.items():
        pos = {s: (d['x'], d['y']) for s, d in c_data['timeline'].items() if 'x' in d}
        _COMET_LIST.append((c_id, pos, c_data['radius']))


# ===== simulate_shot (karalama.py:2005-2081) =====
def simulate_shot(src_id, src_x, src_y, src_radius, angle, speed, current_step, intended_target_id):
    """
    ZERO-ERROR GUARANTEE: bit-identical projectile simulation vs the engine.

    Eski versiyondan farklar:
    - Fleet spawn point: src_radius + 0.1 (the engine's offset in process_moves)
    - The engine's swept_pair_hit (continuous collision) instead of a point-in test
    - For the target the (tl[step-1], tl[step]) pair is used, exactly like the engine
    - point_to_segment_distance for the sun check (same as the engine)

    Returns: (True, arrival_turn) on target hit; (False, None) on miss/obstruction.
    """
    global DB_PLANETS, DB_COMETS

    cos_a, sin_a = math.cos(angle), math.sin(angle)

    # Projectile spawn point with the engine's (src_r + 0.1) offset
    start_x = src_x + (src_radius + _SURFACE_EPS) * cos_a
    start_y = src_y + (src_radius + _SURFACE_EPS) * sin_a

    for transition_step in range(current_step, current_step + 25):
        target_obs_step = transition_step + 1
        if target_obs_step > 500: break

        k = transition_step - current_step + 1  # 1, 2, 3, ...
        # Bu turda filonun segmenti: f_old → f_new
        f_old = (start_x + (k - 1) * speed * cos_a, start_y + (k - 1) * speed * sin_a)
        f_new = (start_x + k * speed * cos_a, start_y + k * speed * sin_a)

        hit_detected = False
        hit_target_id = None

        # --- 1. Planet collision (same order as the engine: break on first hit) ---
        for p_id, p_data in DB_PLANETS.items():
            if p_id == src_id:
                continue
            p_old_d = p_data['timeline'].get(transition_step)
            p_new_d = p_data['timeline'].get(target_obs_step)
            if p_old_d is None or p_new_d is None:
                continue
            p_old = (p_old_d['x'], p_old_d['y'])
            p_new = (p_new_d['x'], p_new_d['y'])
            if _swept_pair_hit(f_old, f_new, p_old, p_new, p_data['radius']):
                hit_detected = True
                hit_target_id = p_id
                break

        # --- 2. Comet collision (uses path ground truth) ---
        if not hit_detected:
            for c_id, c_data in DB_COMETS.items():
                if c_id == src_id:
                    continue
                c_old = _comet_pos_at(c_data, transition_step)
                c_new = _comet_pos_at(c_data, target_obs_step)
                if c_old is None or c_new is None:
                    continue
                if _swept_pair_hit(f_old, f_new, c_old, c_new, c_data['radius']):
                    hit_detected = True
                    hit_target_id = c_id
                    break

        if hit_detected:
            if hit_target_id == intended_target_id:
                # PERFECT TIMING: the projectile hits the intended target exactly this turn!
                return True, k
            else:
                return False, None  # cross traffic / wrong target

        # --- 3. Out of bounds (engine order) ---
        if not (0.0 <= f_new[0] <= _BOARD_SIZE and 0.0 <= f_new[1] <= _BOARD_SIZE):
            return False, None

        # --- 4. Sun obstruction (engine: point_to_segment_distance) ---
        if _point_to_segment_distance((_CENTER, _CENTER), f_old, f_new) < _SUN_RADIUS:
            return False, None

    return False, None


# ===== calculate_interception_master (karalama.py:2084-2222) =====
def calculate_interception_master(source_id, target_id, ships_to_send, current_step):
    """Tier 1.1b cache wrapper. Since the result depends only on
    (src,tgt,current_step,speed) it is memoized by speed -> bit-identical."""
    speed = get_fleet_speed(ships_to_send)
    key = (source_id, target_id, current_step, speed)
    cached = _INTERCEPT_CACHE.get(key)
    if cached is not None:
        return cached
    result = _intercept_impl(source_id, target_id, ships_to_send, current_step)
    _INTERCEPT_CACHE[key] = result
    return result


def _intercept_impl(source_id, target_id, ships_to_send, current_step):
    """Motorla bit-identical interception (Tier 2: yerel binding + inline swept)."""
    global DB_PLANETS, DB_COMETS
    speed = get_fleet_speed(ships_to_send)

    # Tier 2: local bindings for the hot loop
    _plist = _PLANET_LIST
    _comets = DB_COMETS
    _comet_pos = _comet_pos_at
    _ptsd = _point_to_segment_distance
    _swept = _swept_pair_hit
    _abs = abs
    _sqrt = math.sqrt
    _sun = _SUN_RADIUS
    _cen = _CENTER
    _board = _BOARD_SIZE

    src_is_planet = source_id in DB_PLANETS
    src_data = DB_PLANETS[source_id] if src_is_planet else DB_COMETS[source_id]
    if current_step not in src_data['timeline']:
        return None, None, None
    src_x = src_data['timeline'][current_step]['x']
    src_y = src_data['timeline'][current_step]['y']
    src_radius = src_data['radius']

    tgt_is_planet = target_id in DB_PLANETS
    tgt_data = DB_PLANETS[target_id] if tgt_is_planet else DB_COMETS[target_id]
    tgt_radius = tgt_data['radius']
    tgt_tl = tgt_data['timeline'] if tgt_is_planet else None

    for t in range(1, 26):
        arr_step = current_step + t
        if arr_step > 500:
            break

        if tgt_is_planet:
            tgt_pos_arr = tgt_tl.get(arr_step)
            if tgt_pos_arr is None:
                continue
            tgt_x, tgt_y = tgt_pos_arr['x'], tgt_pos_arr['y']
        else:
            tgt_pos_arr = _comet_pos(tgt_data, arr_step)
            if tgt_pos_arr is None:
                continue
            tgt_x, tgt_y = tgt_pos_arr

        dx, dy = tgt_x - src_x, tgt_y - src_y
        dist_centers = math.hypot(dx, dy)
        if dist_centers < 1e-9:
            continue
        travel_dist = max(0.0, dist_centers - src_radius - tgt_radius)
        if travel_dist > t * speed:
            continue

        fire_angle = math.atan2(dy, dx)
        cos_a, sin_a = math.cos(fire_angle), math.sin(fire_angle)
        sc = speed * cos_a
        ss = speed * sin_a
        start_x = src_x + (src_radius + _SURFACE_EPS) * cos_a
        start_y = src_y + (src_radius + _SURFACE_EPS) * sin_a

        path_ok = True
        hit_target_at_t = False

        for k in range(1, t + 1):
            fox = start_x + (k - 1) * sc
            foy = start_y + (k - 1) * ss
            fnx = start_x + k * sc
            fny = start_y + k * ss
            transition_step = current_step + k - 1
            target_obs_step = current_step + k

            # 3a. Gezegen carpismasi (inline swept_pair_hit, motor sirasi)
            hit_id = None
            for p_id, pos, p_rad in _plist:
                if p_id == source_id:
                    continue
                p_old = pos.get(transition_step)
                p_new = pos.get(target_obs_step)
                if p_old is None or p_new is None:
                    continue
                pnx, pny = p_new
                thr = p_rad + speed + 1.0
                if _abs(pnx - fnx) > thr:
                    pox0, poy0 = p_old
                    if _abs(pox0 - fox) > thr:
                        continue
                if _abs(pny - fny) > thr:
                    pox0, poy0 = p_old
                    if _abs(poy0 - foy) > thr:
                        continue
                pox, poy = p_old
                # inline _swept_pair_hit(f_old, f_new, p_old, p_new, p_rad)
                d0x = fox - pox
                d0y = foy - poy
                dvx = (fnx - fox) - (pnx - pox)
                dvy = (fny - foy) - (pny - poy)
                a = dvx * dvx + dvy * dvy
                b = 2.0 * (d0x * dvx + d0y * dvy)
                c = d0x * d0x + d0y * d0y - p_rad * p_rad
                if a < 1e-12:
                    hit = c <= 0.0
                else:
                    disc = b * b - 4.0 * a * c
                    if disc < 0.0:
                        hit = False
                    else:
                        sq = _sqrt(disc)
                        t1 = (-b - sq) / (2.0 * a)
                        t2 = (-b + sq) / (2.0 * a)
                        hit = (t2 >= 0.0 and t1 <= 1.0)
                if hit:
                    hit_id = p_id
                    break

            if hit_id is not None:
                if hit_id == target_id and k == t:
                    hit_target_at_t = True
                else:
                    path_ok = False
                break

            # 3b. Comet carpismasi
            f_old = (fox, foy)
            f_new = (fnx, fny)
            for c_id, c_data in _comets.items():
                if c_id == source_id:
                    continue
                c_old = _comet_pos(c_data, transition_step)
                c_new = _comet_pos(c_data, target_obs_step)
                if c_old is None or c_new is None:
                    continue
                if _swept(f_old, f_new, c_old, c_new, c_data['radius']):
                    hit_id = c_id
                    break

            if hit_id is not None:
                if hit_id == target_id and k == t:
                    hit_target_at_t = True
                else:
                    path_ok = False
                break

            # 3c. Sinir disi
            if not (0.0 <= fnx <= _board and 0.0 <= fny <= _board):
                path_ok = False
                break

            # 3d. Gunes engeli
            if _ptsd((_cen, _cen), f_old, f_new) < _sun:
                path_ok = False
                break

        if hit_target_at_t and path_ok:
            return fire_angle, t, travel_dist

    return None, None, None


# ===== simulate_capture_forward (karalama.py:2224-2269) =====
def simulate_capture_forward(p_id, p_data, arrival_events, start_turn, max_sim_step, player, test_ships):
    """
    Injects a virtual fleet (test_ships) at the target and simulates the battle.
    The simulation is fast-forwarded until NO MORE FLEETS are inbound to that planet.
    Returns True if the planet is ours once the storm settles.
    """
    # Initial state: the settled state of the turn JUST BEFORE our virtual fleet arrives
    curr_owner = p_data['timeline'][start_turn - 1]['owner']
    curr_ships = p_data['timeline'][start_turn - 1]['garrison']

    # OPTIMIZATION: to avoid fast-forwarding 125 turns for nothing,
    # simulate only up to whenever the last incoming attack on this planet lands!
    events_for_planet = arrival_events.get(p_id, {})
    last_event_turn = start_turn
    for event_turn in events_for_planet.keys():
        if start_turn <= event_turn <= max_sim_step:
            last_event_turn = max(last_event_turn, event_turn)

    # Start the simulation
    for t in range(start_turn, last_event_turn + 1):
        # Add production
        if curr_owner != -1:
            curr_ships += p_data['production']

        fleets_this_turn = []

        # Add the real fleets arriving that turn to the list
        if t in events_for_planet:
            fleets_this_turn.extend([f.copy() for f in events_for_planet[t]])

        # INJECT OUR VIRTUAL FLEET OR THE WITHDRAWN GARRISON!
        if t == start_turn:
            if test_ships > 0:
                fleets_this_turn.append({'owner': player, 'ships': test_ships})
            elif test_ships < 0 and curr_owner == player:
                curr_ships += test_ships
                if curr_ships < 0: return False  # withdrawing more ships than the planet has fails outright

        # If anyone arrived that turn, resolve the fight
        if fleets_this_turn:
            curr_owner, curr_ships = resolve_combat(curr_owner, curr_ships, fleets_this_turn)

    # Once the storm settles (no fleets left), do we own the planet?
    return curr_owner == player


# ===== enumerate_shots: flat candidate-shot list for ML (NO greedy combine) =====
def enumerate_shots(my_planets, target_planets, current_step):
    """EXACTLY the same enumeration as stage 1 of generate_swarm, but returns a flat
    shot list without combining. This is the candidate unit the ML scorer scores.

    Each shot: {from_id, target_id, fire_turn, arrival_turn, ships, angle}.
    Config: 5 fire_turn × |mine| × |target| × 10 filo (surplus/10 step).
    """
    shots = []
    for t_fire in range(current_step, min(501, current_step + 5)):
        for m_id in my_planets:
            surplus = DB_PLANETS[m_id]['timeline'][t_fire].get('surplus', 0)
            if surplus <= 0:
                continue
            step_size = 1 if surplus <= 10 else int(surplus / 10)
            for t_id in target_planets:
                for ships in range(1, int(surplus) + 1, step_size):
                    angle, arr_turns, _ = calculate_interception_master(m_id, t_id, ships, t_fire)
                    if angle is not None:
                        arr_step = min(500, t_fire + arr_turns)
                        shots.append({
                            'from_id': m_id,
                            'target_id': t_id,
                            'fire_turn': t_fire,
                            'arrival_turn': arr_step,
                            'ships': ships,
                            'angle': angle,
                        })
    return shots


# ===== generate_swarm_and_single_moves (karalama.py:3007-3139) =====
def generate_swarm_and_single_moves(my_planets, elite_targets, current_step):
    global DB_PLANETS

    # STAGE 1: RECORD ALL POSSIBILITIES INTO THE DICT
    possible_actions = {t_id: [] for t_id in elite_targets}

    # Scan the next 5 turns
    for t_fire in range(current_step, min(501, current_step + 5)):  # MOD: 20 -> 5 tur
        for m_id in my_planets:
            surplus = DB_PLANETS[m_id]['timeline'][t_fire].get('surplus', 0)
            if surplus <= 0:
                continue

            # Run this computation for every elite target
            for t_id in elite_targets:

                # TIMEOUT GUARD: step in sensible increments instead of trying 200 ship counts one by one
                step_size = 1 if surplus <= 10 else int(surplus / 10)  # MOD: 25 -> 10 filo

                for ships in range(1, int(surplus) + 1, step_size):
                    angle, arr_turns, _ = calculate_interception_master(m_id, t_id, ships, t_fire)

                    if angle is not None:
                        arr_step = min(500, t_fire + arr_turns)
                        possible_actions[t_id].append({
                            'from_id': m_id,
                            'fire_turn': t_fire,
                            'arrival_turn': arr_step,
                            'ships': ships,
                            'angle': angle
                        })

    all_possible_planned_moves = []

    # STAGE 2: FILTER COMBINATIONS PER TARGET
    for t_id, actions in possible_actions.items():

        # Group all projectiles headed to this target by arrival_turn
        # (look-ahead-25-turns rule)
        arrivals_by_turn = {}
        for act in actions:
            arr = act['arrival_turn']
            if current_step < arr <= current_step + 25:
                if arr not in arrivals_by_turn:
                    arrivals_by_turn[arr] = []
                arrivals_by_turn[arr].append(act)

        for arr_step, acts_at_turn in arrivals_by_turn.items():
            cost = DB_PLANETS[t_id]['timeline'][arr_step].get('cost_to_take', 0)
            if DB_PLANETS[t_id]['timeline'][arr_step].get('owner', -1) != -1:
                cost = cost * 1.1

            # RULE: max = the sum of the largest fleet available from each source planet
            max_from_sources = {}
            for act in acts_at_turn:
                src = act['from_id']
                if src not in max_from_sources or act['ships'] > max_from_sources[src]['ships']:
                    max_from_sources[src] = act

            maks_total = sum(item['ships'] for item in max_from_sources.values())

            # RULE: if max < cost, skip that target's turn
            if maks_total < cost:
                continue

            # --- EFFICIENT SWARM LOGIC ---

            # 1. Sort sources by ship count, SMALLEST TO LARGEST
            sorted_sources = sorted(
                [(src, max_act) for src, max_act in max_from_sources.items()],
                key=lambda x: x[1]['ships'],
                reverse=False  # small -> large
            )

            # 2. Greedy accumulation (add the smallest until cost is exceeded)
            combo_moves = []
            current_total_ships = 0

            for src, act in sorted_sources:
                combo_moves.append(act)
                current_total_ships += act['ships']

                # The moment cost is exceeded, package this combination as an operation
                if current_total_ships >= cost:
                    # 1. Flight time and remaining time
                    travel_time = arr_step - current_step
                    time_left = 500 - arr_step

                    # 2. Production potential and base yield
                    target_production = float(DB_PLANETS[t_id]['production'])
                    target_owner = DB_PLANETS[t_id]['timeline'].get(arr_step, {}).get('owner', -1)

                    # 3. Strategic multiplier (swing multiplier)
                    if target_owner == -1:  # neutral planet
                        swing_multiplier = 1.0
                    elif target_owner != 0:  # enemy planet
                        swing_multiplier = 2.0
                    else:  # Kendi gezegenimizi savunma / kurtarma (Rescue/Reinforce)
                        swing_multiplier = 1.5

                        # 4. Expected total yield
                    # (strategic ships this planet will produce over the remaining turns)
                    expected_yield = target_production * time_left * swing_multiplier

                    # 5. Capital efficiency (net profit)
                    # total_ships: cost of the single fleet (single) or all fleets combined (multi)
                    net_value = expected_yield - cost

                    # 6. Risk and opportunity cost (risk penalty)
                    # Risk grows superlinearly with distance, not linearly.
                    # The 1.5 exponent yields a risk-adjusted return, similar in spirit to a
                    # "Sharpe ratio" in algorithmic trading.
                    risk_penalty = travel_time ** 1.5

                    # FINAL PROFIT
                    profit_x = net_value / (risk_penalty + 1e-6)  # 1e-6 guards against division by zero

                    all_possible_planned_moves.append({
                        'type': '_',
                        'moves': list(combo_moves),  # all fleets accumulated so far
                        'target_id': t_id,
                        'arrival_turn': arr_step,
                        'total_ships': current_total_ships,
                        'profit_x': profit_x  # (float(DB_PLANETS[t_id]['timeline'][arr_step].get('value', 0)))
                    })
                    # Note: no 'break' here, because adding more planets (overkill)
                    # can make the capture safer.
                    # Add a 'break' if you want the minimum-ship variant.
                    break

    return all_possible_planned_moves


# ===== process_active_operations (karalama.py:3191-3270) =====
def process_active_operations(current_step, moves):
    global DB_PLANETS, ACTIVE_OPERATIONS

    completed_ops = []

    for op_id, op in ACTIVE_OPERATIONS.items():
        op_moves = op['moves']
        target_id = op['target_id']
        arrival_turn = op['arrival_turn']
        cost = DB_PLANETS[target_id]['timeline'][arrival_turn].get('cost_to_take', 0)

        has_future_shots = False
        unfired_ships = 0

        opgo = True
        opgo_ships = 0

        for move in op_moves:
            ships = move['ships']
            fire_turn = move['fire_turn']
            if fire_turn >= current_step:
                opgo_ships += ships

        if cost > opgo_ships or cost <= 0:
            completed_ops.append(op_id)
            continue

        # CHECK 2: do the source planets have enough ships at their fire turns?
        can_afford = True
        for move in op_moves:
            src_id = move['from_id']
            fire_turn = move['fire_turn']
            ships = move['ships']

            available = DB_PLANETS[src_id]['timeline'].get(fire_turn, {}).get('surplus', 0)
            if available < ships:
                can_afford = False
                break

        if not can_afford:
            continue

        for move in op_moves:
            src_id = move['from_id']
            fire_turn = move['fire_turn']
            ships = move['ships']

            # Process only shots firing this turn or later (past ones are already projectiles in the engine)
            if fire_turn >= current_step:
                if fire_turn == current_step:
                    moves.append([src_id, move['angle'], ships])
                    # Deduct surplus and garrison from the source planet (reservation)
                    for t in range(current_step, min(current_step + 50, 501)):
                        if t in DB_PLANETS[src_id]['timeline']:
                            DB_PLANETS[src_id]['timeline'][t]['surplus'] -= ships
                            DB_PLANETS[src_id]['timeline'][t]['garrison'] -= ships
                else:
                    has_future_shots = True
                    # Deduct surplus and garrison from the source planet (reservation)
                    for t in range(current_step, min(current_step + 50, 501)):
                        if t in DB_PLANETS[src_id]['timeline']:
                            DB_PLANETS[src_id]['timeline'][t]['surplus'] -= ships
                unfired_ships += ships

        # Deduct the target's cost from the arrival turn onward (ONLY for not-yet-airborne shots)
        if unfired_ships > 0:
            for t in range(current_step, min(current_step + 50, 501)):
                if t in DB_PLANETS[target_id]['timeline']:
                    old_cost = DB_PLANETS[target_id]['timeline'][t].get('cost_to_take', 0)
                    DB_PLANETS[target_id]['timeline'][t]['cost_to_take'] = max(0, old_cost - unfired_ships)

        # If this operation has no more shots to fire, mark it for deletion
        if not has_future_shots:
            completed_ops.append(op_id)

    # Remove finished operations from the dict
    for op_id in completed_ops:
        del ACTIVE_OPERATIONS[op_id]


# ===== dispatch_planned_operations (karalama.py:3271-3335) =====
def dispatch_planned_operations(planned_moves, current_step, moves):
    global DB_PLANETS, ACTIVE_OPERATIONS, OP_COUNTER

    for op in planned_moves:
        target_id = op['target_id']
        op_moves = op['moves']
        arrival_turn = op['arrival_turn']
        total_ships = op['total_ships']

        # CHECK 1: if the target's cost at arrival is <= 0 (overkill guard)
        current_target_cost = DB_PLANETS[target_id]['timeline'].get(arrival_turn, {}).get('cost_to_take', 0)
        if current_target_cost <= 0:
            continue

        # CHECK 2: do the source planets have enough ships at their fire turns?
        can_afford = True
        for move in op_moves:
            src_id = move['from_id']
            fire_turn = move['fire_turn']
            ships = move['ships']

            available = DB_PLANETS[src_id]['timeline'].get(fire_turn, {}).get('surplus', 0)
            if available < ships:
                can_afford = False
                break

        if not can_afford:
            continue

        # 3. EXECUTION AND BOOKKEEPING
        has_future_shots = False
        for move in op_moves:
            src_id = move['from_id']
            fire_turn = move['fire_turn']
            ships = move['ships']

            if fire_turn == current_step:
                moves.append([src_id, move['angle'], ships])
                # Reserve the source's surplus
                for t in range(current_step, min(current_step + 50, 501)):
                    if t in DB_PLANETS[src_id]['timeline']:
                        DB_PLANETS[src_id]['timeline'][t]['surplus'] -= ships
                        DB_PLANETS[src_id]['timeline'][t]['garrison'] -= ships

            else:
                has_future_shots = True
                # Reserve the source's surplus
                for t in range(current_step, min(current_step + 50, 501)):
                    if t in DB_PLANETS[src_id]['timeline']:
                        DB_PLANETS[src_id]['timeline'][t]['surplus'] -= ships

        # Deduct the target's cost from arrival onward
        for t in range(current_step, min(current_step + 50, 501)):
            if t in DB_PLANETS[target_id]['timeline']:
                old_cost = DB_PLANETS[target_id]['timeline'][t].get('cost_to_take', 0)
                DB_PLANETS[target_id]['timeline'][t]['cost_to_take'] = max(0, old_cost - total_ships)

        # 4. ADD TO ACTIVE OPERATIONS
        # If the operation has future launches, record it in the dict (memory)
        if has_future_shots:
            op_id = f"op_{current_step}_{OP_COUNTER}"
            ACTIVE_OPERATIONS[op_id] = op
            OP_COUNTER += 1





import time
_PROFIT="inv_arr"
_TOPN=3
_STEPS=10
_HARD=1.6
_RESERVE=8.0

"""agent9x = agent9'un BIREBIR stratejisi + newbot.core engine-exact fizik.
Saf fizik ablasyonu: agent9 (main.py simple-fizik) vs agent9x (engine-exact)."""

# Adaptive time budget: up to the 2s hard per-turn cap (1.85 safety margin);
# keeps _RESERVE seconds in the overage pool (never disqualifies).


def _deadline(obs):
    ov = obs.get("remainingOverageTime", 60.0) if isinstance(obs, dict) else getattr(obs, "remainingOverageTime", 60.0)
    try:
        ov = float(ov)
    except (TypeError, ValueError):
        ov = 60.0
    # 1s "free" + pool excess (minus the reserve), capped at 1.85s
    return min(_HARD, 1.0 + max(0.0, ov - _RESERVE))



def agent(obs):
    _t0 = time.perf_counter()
    _dl = _deadline(obs)
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    cs = obs.get("step", 0) if isinstance(obs, dict) else getattr(obs, "step", 0)
    av = obs.get("angular_velocity", 0) if isinstance(obs, dict) else obs.angular_velocity
    raw_init = obs.get("initial_planets", []) if isinstance(obs, dict) else obs.initial_planets
    initial_planets = {p[0]: Planet(*p) for p in raw_init}
    update_master_database(obs, cs, av, initial_planets)
    DBP, DBC = DB_PLANETS, DB_COMETS

    moves = []
    cands = []
    no_fire_target = set()
    no_fire_from = set()
    max_sim = min(500, cs + 25)
    targets = [p for p, d in DBP.items() if d['timeline'].get(max_sim, d['timeline'][cs])['owner'] != player]
    prods = sorted({DBP[t]['production'] for t in targets}, reverse=True)
    top_prods = prods[:_TOPN] if prods else []
    elite = [t for t in targets if DBP[t]['production'] in top_prods]
    my = [p for p, d in DBP.items() if d['timeline'][cs]['owner'] == player]

    for m in my:
        if time.perf_counter() - _t0 > _dl:  # adaptive time cap: cut candidate generation
            break
        if DBP[m]['timeline'].get(cs + 1, {}).get('cost_to_take', 0) > 0:
            continue
        for t_fire in range(cs, min(501, cs + 5)):
            avail = DBP[m]['timeline'][t_fire].get('surplus', 0)
            if avail <= 0:
                continue
            for t in elite:
                fc = [info.get('cost_to_take', 0) for tt, info in DBP[t]['timeline'].items()
                      if tt > t_fire and 'cost_to_take' in info]
                mfc = max(1, min(fc) if fc else 1)
                if mfc > avail:
                    continue
                best_s = best_a = best_arr = None
                best_p = -1e9
                step = 1 if avail <= _STEPS else int(avail / _STEPS)
                for ts in range(mfc, int(avail) + 1, step):
                    a, art, _ = calculate_interception_master(m, t, ts, t_fire)
                    if a is not None:
                        arr = min(500, t_fire + art)
                        cost = DBP[t]['timeline'][arr].get('cost_to_take', 0)
                        if ts >= cost:
                            if _PROFIT == "value":
                                tprod = float(DBP[t]['production'])
                                p = (tprod * max(0, 500 - arr)) / (arr * arr)
                            elif _PROFIT == "prod_arr":
                                p = float(DBP[t]['production']) / arr
                            else:
                                p = 1.0 / arr
                            if p > best_p:
                                best_p = p; best_s = ts; best_a = a; best_arr = arr
                if best_s is not None:
                    cands.append({'from_id': m, 'target_id': t, 'ships': best_s, 'angle': best_a,
                                  'fire_turn': t_fire, 'arrival_turn': best_arr, 'profit_x': best_p})

    cands.sort(key=lambda x: x['profit_x'], reverse=True)
    for mv in cands:
        if mv['target_id'] in no_fire_target or mv['from_id'] in no_fire_from:
            continue
        if mv['fire_turn'] == cs:
            if DBP[mv['from_id']]['timeline'][cs]['surplus'] >= mv['ships']:
                moves.append([mv['from_id'], mv['angle'], mv['ships']])
                DBP[mv['from_id']]['timeline'][cs]['garrison'] -= mv['ships']
                DBP[mv['from_id']]['timeline'][cs]['surplus'] -= mv['ships']
                no_fire_target.add(mv['target_id'])
                for tf in range(mv['arrival_turn'], 501):
                    if tf in DBP[mv['target_id']]['timeline']:
                        oc = DBP[mv['target_id']]['timeline'][tf].get('cost_to_take', 0)
                        DBP[mv['target_id']]['timeline'][tf]['cost_to_take'] = max(0, oc - mv['ships'])
        elif mv['fire_turn'] > cs:
            no_fire_target.add(mv['target_id'])
            no_fire_from.add(mv['from_id'])

    if elite:
        fx = sum(DBP[t]['timeline'][cs]['x'] for t in elite) / len(elite)
        fy = sum(DBP[t]['timeline'][cs]['y'] for t in elite) / len(elite)
        fs = {m: math.hypot(DBP[m]['timeline'][cs]['x'] - fx, DBP[m]['timeline'][cs]['y'] - fy) for m in my}
        for m in my:
            if time.perf_counter() - _t0 > _dl:
                break
            surp = DBP[m]['timeline'][cs].get('surplus', 0)
            if surp >= 20 and m not in no_fire_from:
                mx, myy = DBP[m]['timeline'][cs]['x'], DBP[m]['timeline'][cs]['y']
                closest = 999
                for t in elite:
                    fcl = [info.get('cost_to_take', 0) for tt, info in DBP[t]['timeline'].items()
                           if tt > cs and 'cost_to_take' in info]
                    if (min(fcl) if fcl else 1) == 0:
                        continue
                    closest = min(closest, math.hypot(mx - DBP[t]['timeline'][cs]['x'], myy - DBP[t]['timeline'][cs]['y']))
                if closest < 35.0:
                    continue
                bt = ba = None; bst = 999
                for al in my:
                    if al == m:
                        continue
                    if fs[al] < fs[m] - 10.0:
                        a, art, _ = calculate_interception_master(m, al, surp, cs)
                        if a is not None and art < bst:
                            bst = art; bt = al; ba = a
                if bt is not None:
                    moves.append([m, ba, surp])
                    DBP[m]['timeline'][cs]['garrison'] -= surp
                    DBP[m]['timeline'][cs]['surplus'] -= surp

    for m in my:
        if time.perf_counter() - _t0 > _dl:
            break
        if DBP[m]['timeline'].get(min(500, cs + 25), {}).get('owner', player) != player:
            if DBP[m]['timeline'].get(cs + 1, {}).get('owner', player) != player:
                g = DBP[m]['timeline'][cs]['garrison']
                if g > 0:
                    bt = ba = None; bst = 999
                    for p in DBP.keys():
                        if p == m:
                            continue
                        tnt = DBP[p]['timeline'].get(cs + 1, {})
                        if tnt.get('owner', -1) == player or tnt.get('cost_to_take', 0) == 0:
                            a, art, _ = calculate_interception_master(m, p, g, cs)
                            if a is not None and art < bst:
                                bst = art; bt = p; ba = a
                    if bt is not None:
                        moves.append([m, ba, g])
                        DBP[m]['timeline'][cs]['garrison'] = 0

    for c in [c for c, d in DBC.items() if cs in d['timeline'] and d['timeline'][cs]['owner'] == player]:
        csh = DBC[c]['timeline'][cs]['garrison']
        if csh <= 0:
            continue
        best = None; ma = 999
        for t in elite:
            a, art, _ = calculate_interception_master(c, t, csh, cs)
            if a is not None and art < ma:
                ma = art; best = [c, a, csh]
        if best is None:
            for t in my:
                a, art, _ = calculate_interception_master(c, t, csh, cs)
                if a is not None and art < ma:
                    ma = art; best = [c, a, csh]
        if best:
            moves.append(best)
    return moves

