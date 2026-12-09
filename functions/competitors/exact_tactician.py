"""Independent tactical Orbit Wars bot built on exact `forecast()` + `TargetSolver`.

Designed as a strong, clean, non-Subham/non-orbit_lite benchmark competitor:
  1. Exact 50-turn arrival forecast (`functions/forecast.py`) tracks every
     in-flight fleet's true arrival, sun crash, and projected garrison.
  2. Exact safe-surplus computation prevents self-bleeding under attack.
  3. Emergency defense rescues friendly planets projected to flip hostile.
  4. Comet lifecycle awareness evacuates expiring comets and captures early ones.
  5. ROI-ranked expansion + multi-planet coordinated assaults against high-prod
     targets, verified tick-by-tick via `TargetSolver`.
"""

import math
import numpy as np

from functions.forecast import BUCKET_END, HORIZON, forecast
from functions.sim import (
    CENTER,
    P_ID,
    P_OWNER,
    P_PROD,
    P_RADIUS,
    P_SHIPS,
    P_X,
    P_Y,
    make_state_from_obs,
)
from functions.targeting import TargetSolver


def _get(obs, key, default=None):
    return obs.get(key, default) if isinstance(obs, dict) else getattr(obs, key, default)


def _n_players_from_obs(obs, state):
    owners = {int(o) for o in state["planets"][:, P_OWNER] if int(o) >= 0}
    me = int(_get(obs, "player", 0))
    owners.add(me)
    return 4 if (max(owners, default=1) >= 2 or len(owners) > 2) else 2


def _bucket_for_eta(eta):
    for b, end in enumerate(BUCKET_END):
        if eta <= end:
            return b
    return len(BUCKET_END) - 1


def _projected_at(fc, row, planets, comet_len, path_idx, eta):
    """Return `(owner, ships)` projected for planet `row` at turn `eta`."""
    b = _bucket_for_eta(eta)
    end = BUCKET_END[b]
    owner = int(fc["proj_owner"][row, b])
    ships = int(fc["proj_ships"][row, b])
    # Adjust linearly for production between `eta` and `end` (small delta for buckets 10-12)
    if owner != -1 and end > eta:
        prod = int(planets[row, P_PROD])
        rem = end - eta
        if comet_len[row] > 0:
            alive_after = max(0, int(comet_len[row]) - 1 - int(path_idx[row]) - eta)
            rem = min(rem, alive_after)
        ships = max(0, ships - prod * rem)
    return owner, ships


def agent(obs, config=None):
    me = int(_get(obs, "player", 0))
    step = int(_get(obs, "step", 0))
    ep_steps = int(_get(config, "episodeSteps", 500) if config is not None else 500)
    turns_left = max(1, ep_steps - 1 - step)

    state = make_state_from_obs(obs)
    planets = state["planets"]
    n = len(planets)
    if n == 0:
        return []

    n_players = _n_players_from_obs(obs, state)
    fc = forecast(state, n_players)
    solver = TargetSolver(obs, max_turns=min(32, turns_left))

    pids = planets[:, P_ID].astype(np.int64)
    owners = planets[:, P_OWNER].astype(np.int64)
    ships = planets[:, P_SHIPS].astype(np.int64)
    prods = planets[:, P_PROD].astype(np.int64)
    xs, ys = planets[:, P_X], planets[:, P_Y]
    comet_len = state["comet_len"]
    path_idx = state["path_index"]

    mine = [i for i in range(n) if owners[i] == me]
    if not mine:
        return []

    # 1. Exact safe surplus per owned planet (min garrison we can spare without losing it)
    proj_owner = fc["proj_owner"]
    proj_ships = fc["proj_ships"]
    incoming = fc["incoming"]

    spare = {}
    in_danger = []  # (row, flip_turn, deficit)
    for i in mine:
        is_comet = comet_len[i] > 0
        comet_ttl = (int(comet_len[i]) - 1 - int(path_idx[i])) if is_comet else turns_left
        # Check if planet flips away from us within the forecast horizon
        flip_b = None
        for b in range(len(BUCKET_END)):
            if is_comet and BUCKET_END[b] >= comet_ttl:
                break
            if proj_owner[i, b] != me:
                flip_b = b
                break
        if flip_b is not None:
            deficit = int(proj_ships[i, flip_b]) + 2
            in_danger.append((i, BUCKET_END[flip_b], deficit))
            spare[i] = 0
        else:
            # Safe surplus bounded by minimum future garrison across threat window
            hostile_inc = int(incoming[i, :, :].sum() - incoming[i, :, me].sum())
            if hostile_inc > 0:
                min_g = int(ships[i])
                for b in range(len(BUCKET_END)):
                    if proj_owner[i, b] == me:
                        min_g = min(min_g, int(proj_ships[i, b]))
                spare[i] = max(0, min(int(ships[i]) - 1, min_g - 1))
            else:
                # Frontline buffer: keep a tiny buffer near enemies, otherwise free to invest
                reserve = 1 if step < 80 else 2
                spare[i] = max(0, int(ships[i]) - reserve)

    moves = []
    used_src = set()
    claimed_targets = {}  # row -> extra friendly ships we committed this turn

    # 2. Evacuate expiring comets (1-2 turns left) to nearest safe friendly planet
    safe_homes = [i for i in mine if comet_len[i] == 0 and spare[i] >= 0]
    for i in mine:
        if comet_len[i] > 0:
            ttl = int(comet_len[i]) - 1 - int(path_idx[i])
            if ttl <= 2 and ships[i] > 0 and safe_homes:
                best_h = min(safe_homes, key=lambda h: math.hypot(xs[h] - xs[i], ys[h] - ys[i]))
                hit = solver.solve(int(pids[i]), int(pids[best_h]), int(ships[i]))
                if hit is not None:
                    moves.append([int(pids[i]), float(hit[0]), int(ships[i])])
                    used_src.add(i)
                    spare[i] = 0

    # 3. Emergency defense: rescue threatened friendly planets if worth saving
    in_danger.sort(key=lambda x: (-int(prods[x[0]]), x[1]))
    for tgt, flip_turn, deficit in in_danger:
        if comet_len[tgt] > 0 and (int(comet_len[tgt]) - 1 - int(path_idx[tgt])) < 10:
            continue
        helpers = sorted(
            [s for s in mine if s != tgt and s not in used_src and spare[s] >= 2],
            key=lambda s: math.hypot(xs[s] - xs[tgt], ys[s] - ys[tgt]),
        )[:6]
        rem_need = deficit
        rescue_plan = []
        for s in helpers:
            send = min(spare[s], rem_need)
            hit = solver.solve(int(pids[s]), int(pids[tgt]), send)
            if hit is not None and hit[1] <= flip_turn + 1:
                rescue_plan.append((s, hit[0], send))
                rem_need -= send
                if rem_need <= 0:
                    break
        if rem_need <= 0:
            for s, ang, send in rescue_plan:
                moves.append([int(pids[s]), float(ang), int(send)])
                spare[s] -= send
                used_src.add(s)
        elif ships[tgt] >= 4 and tgt not in used_src and flip_turn <= 3 and safe_homes:
            # Unsavable planet falling soon: evacuate garrison to nearest safe friendly!
            best_h = min(safe_homes, key=lambda h: math.hypot(xs[h] - xs[tgt], ys[h] - ys[tgt]))
            hit = solver.solve(int(pids[tgt]), int(pids[best_h]), int(ships[tgt]))
            if hit is not None:
                moves.append([int(pids[tgt]), float(hit[0]), int(ships[tgt])])
                used_src.add(tgt)

    # 4. Compute map enemy center for frontline awareness
    enemies = [i for i in range(n) if owners[i] != -1 and owners[i] != me]
    if enemies:
        ex_c = float(np.mean(xs[enemies]))
        ey_c = float(np.mean(ys[enemies]))
    else:
        ex_c, ey_c = CENTER, CENTER

    # 5. Build candidate targets (planets NOT projected to be ours at end of horizon)
    targets = []
    for t in range(n):
        if proj_owner[t, -1] == me:
            continue
        if comet_len[t] > 0:
            ttl = int(comet_len[t]) - 1 - int(path_idx[t])
            if ttl < 12:
                continue
        targets.append(t)

    # 6. Single-source high-ROI greedy assignments (cap to top-8 surplus planets per turn for speed)
    active_sources = sorted(
        [s for s in mine if s not in used_src and spare[s] >= 2],
        key=lambda s: -spare[s],
    )[:8]
    eval_horizon = min(65, turns_left)

    for _round in range(len(active_sources)):
        best_score = 0.0
        best_move = None  # (src, tgt, angle, send, eta)

        for s in active_sources:
            if s in used_src or spare[s] < 2:
                continue
            # Check up to 6 closest candidate targets per source for speed
            cand_t = sorted(
                (t for t in targets if t not in claimed_targets),
                key=lambda t: math.hypot(xs[t] - xs[s], ys[t] - ys[s]),
            )[:6]
            for t in cand_t:
                # Quick lower bound on needed ships using current distance & max speed
                d = math.hypot(xs[t] - xs[s], ys[t] - ys[s])
                if d > 85.0:
                    continue
                est_eta = max(1, int(math.ceil(max(0.0, d - float(planets[s, P_RADIUS] + planets[t, P_RADIUS])) / 4.5)))
                if est_eta >= turns_left - 1:
                    continue
                p_own, p_ships = _projected_at(fc, t, planets, comet_len, path_idx, est_eta)
                if p_own == me:
                    continue
                # Refine ship count once with exact TargetSolver ETA
                need = p_ships + (2 if p_own != -1 else 1)
                if need > spare[s]:
                    continue
                hit = solver.solve(int(pids[s]), int(pids[t]), need)
                if hit is None:
                    continue
                ang, eta = hit
                if eta >= turns_left:
                    continue
                p_own2, p_ships2 = _projected_at(fc, t, planets, comet_len, path_idx, eta)
                if p_own2 == me:
                    continue
                need2 = p_ships2 + (2 if p_own2 != -1 else 1)
                if need2 > spare[s]:
                    continue
                if need2 != need:
                    hit2 = solver.solve(int(pids[s]), int(pids[t]), need2)
                    if hit2 is None:
                        continue
                    ang, eta = hit2
                    if eta >= turns_left:
                        continue

                # Value of capturing `t`: future production gain + enemy denial - ship cost
                rem_prod_turns = max(0, eval_horizon - eta)
                if comet_len[t] > 0:
                    ttl = int(comet_len[t]) - 1 - int(path_idx[t])
                    rem_prod_turns = min(rem_prod_turns, max(0, ttl - eta))
                if rem_prod_turns <= 0 and p_own2 == -1:
                    continue

                is_enemy = (p_own2 != -1 and p_own2 != me)
                # Capturing enemy planet swings production by 2x (we gain + they lose) & swings ship balance!
                prod_swing = float(prods[t]) * rem_prod_turns * (2.2 if is_enemy else 1.0)
                # Vulture bonus if enemy fleets are already weakening a neutral right before we land
                enemy_inc = int(incoming[t, :, :].sum() - incoming[t, :, me].sum())
                vulture_bonus = 10.0 if (not is_enemy and enemy_inc > 0 and p_ships2 < int(ships[t])) else 0.0
                # Slight preference for faster captures and central/frontline planets
                cost = float(need2) + 0.35 * eta
                score = (prod_swing + vulture_bonus - 0.85 * need2) / (cost + 4.0)
                if is_enemy and turns_left <= 40:
                    score *= 1.5  # Endgame: prioritize flipping enemy planets directly
                if score > best_score:
                    best_score = score
                    best_move = (s, t, ang, need2, eta)

        if best_move is None:
            break
        s, t, ang, send, _ = best_move
        moves.append([int(pids[s]), float(ang), int(send)])
        spare[s] -= send
        used_src.add(s)
        claimed_targets[t] = send

    # 7. Coordinated multi-planet assault on highest-value uncaptured target if we have pooled surplus
    remaining_src = [s for s in mine if s not in used_src and spare[s] >= 4]
    if len(remaining_src) >= 2 and targets:
        best_coop = None
        best_coop_val = 0.0
        for t in targets:
            if t in claimed_targets:
                continue
            if comet_len[t] > 0 and (int(comet_len[t]) - 1 - int(path_idx[t])) < 18:
                continue
            near = sorted(remaining_src, key=lambda s: math.hypot(xs[s] - xs[t], ys[s] - ys[t]))[:3]
            if sum(spare[s] for s in near) < int(ships[t]) + 6:
                continue
            # Check worst ETA among top-3 helpers
            max_eta = 0
            shots = []
            total_avail = 0
            for s in near:
                send = max(4, int(spare[s] * 0.85))
                hit = solver.solve(int(pids[s]), int(pids[t]), send)
                if hit is None or hit[1] > min(35, turns_left - 2):
                    continue
                shots.append((s, hit[0], send, hit[1]))
                max_eta = max(max_eta, hit[1])
                total_avail += send
            if len(shots) < 2:
                continue
            p_own, p_ships = _projected_at(fc, t, planets, comet_len, path_idx, max_eta)
            if p_own == me:
                continue
            need = p_ships + (4 if p_own != -1 else 2)
            if total_avail < need:
                continue
            is_enemy = (p_own != -1 and p_own != me)
            rem_t = max(0, eval_horizon - max_eta)
            val = (float(prods[t]) * rem_t * (2.2 if is_enemy else 1.0) - 0.9 * need) / (need + max_eta + 5.0)
            if val > best_coop_val:
                best_coop_val = val
                best_coop = (t, shots, need)

        if best_coop is not None:
            t, shots, need = best_coop
            # Trim excess proportionally so we don't overcommit
            rem = need
            for s, ang, avail, _ in shots:
                send = min(avail, rem)
                if send <= 0:
                    break
                if send != avail:
                    hit = solver.solve(int(pids[s]), int(pids[t]), send)
                    if hit is None:
                        continue
                    ang = hit[0]
                moves.append([int(pids[s]), float(ang), int(send)])
                spare[s] -= send
                used_src.add(s)
                rem -= send
                if rem <= 0:
                    break

    # 8. Rear-to-frontline logistics: feed idle backline surplus to frontline planet closest to enemy
    if enemies and len(mine) >= 3:
        frontline = min(
            [i for i in mine if comet_len[i] == 0],
            key=lambda i: math.hypot(xs[i] - ex_c, ys[i] - ey_c),
            default=None,
        )
        if frontline is not None:
            front_d = math.hypot(xs[frontline] - ex_c, ys[frontline] - ey_c)
            for s in mine:
                if s in used_src or s == frontline or spare[s] < 12 or comet_len[s] > 0:
                    continue
                if math.hypot(xs[s] - ex_c, ys[s] - ey_c) > front_d + 18.0:
                    send = int(spare[s] * 0.75)
                    hit = solver.solve(int(pids[s]), int(pids[frontline]), send)
                    if hit is not None and hit[1] < turns_left - 4:
                        moves.append([int(pids[s]), float(hit[0]), int(send)])
                        used_src.add(s)

    return moves
