"""Cerebellum (targeting reflex): exact discrete-tick orbital intercept solver.

Maps `(source_planet_id, target_planet_id, num_ships)` to an exact launch angle
and arrival time `(angle, eta)` verified against the true Orbit Wars collision
rules in `sim.py`:
  - handles static planets, orbiting planets (including the turn-0 pause), and
    comets along their exact published paths (never aiming after comet expiry),
  - handles slow fleets intercepting faster-orbiting planets without fixed-point
    divergence,
  - verifies every candidate shot tick-by-tick against the sun, board edges, and
    moving planets (including list-order priority).

Usage:
    hit = aim(obs, src_id, target_id, ships)       # -> (angle, eta) or None
    move = resolve_move(obs, src_id, target_id, ships)  # -> [src_id, angle, ships] or None

    # Or reuse precomputed trajectories across multiple launches on the same turn:
    solver = TargetSolver(obs)
    hit = solver.solve(src_id, target_id, ships)
"""

import math

import numpy as np

from functions.sim import (
    BOARD_SIZE,
    CENTER,
    LAUNCH_CLEARANCE,
    P_ID,
    P_RADIUS,
    P_X,
    P_Y,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
    fleet_speed,
    make_state_from_obs,
    point_to_segment_distance,
    swept_pair_hit,
)

DEFAULT_MAX_TURNS = 80


def _precompute_trajectories(state, max_turns):
    """Exact planet positions for ticks k = 0..max_turns.

    Returns:
      pos      (max_turns + 1, n, 2) float64  position at end of tick k (k=0 is now)
      present  (max_turns + 1, n) bool        planet is checked for collisions during tick k
      survives (max_turns + 1, n) bool        planet is still alive for combat after tick k
    """
    planets = state["planets"]
    n = len(planets)
    w = state["angular_velocity"]
    step0 = state["step"]

    pos = np.empty((max_turns + 1, n, 2), dtype=np.float64)
    present = np.zeros((max_turns + 1, n), dtype=bool)
    survives = np.zeros((max_turns + 1, n), dtype=bool)
    pos[0] = planets[:, P_X : P_Y + 1]
    present[0] = True
    survives[0] = True

    # Identify orbiting base planets and their starting polar coordinates.
    is_comet = state["comet_len"] > 0
    dx0 = state["initial_xy"][:, 0] - CENTER
    dy0 = state["initial_xy"][:, 1] - CENTER
    orbit_r = np.hypot(dx0, dy0)
    init_ang = np.arctan2(dy0, dx0)
    is_orbit = ~is_comet & (np.nan_to_num(orbit_r, nan=np.inf) + planets[:, P_RADIUS] < ROTATION_RADIUS_LIMIT)

    for k in range(1, max_turns + 1):
        # Engine step during tick k is step0 + k - 1 (at step 0, planets do not move on tick 1).
        engine_step = step0 + k - 1
        pos[k] = pos[k - 1]
        present[k, ~is_comet] = True
        survives[k, ~is_comet] = True

        if np.any(is_orbit):
            ang = init_ang[is_orbit] + w * engine_step
            pos[k, is_orbit, 0] = CENTER + orbit_r[is_orbit] * np.cos(ang)
            pos[k, is_orbit, 1] = CENTER + orbit_r[is_orbit] * np.sin(ang)

        for i in np.flatnonzero(is_comet):
            idx_prev = state["path_index"][i] + k - 1
            idx = idx_prev + 1
            length = state["comet_len"][i]
            if idx_prev >= length:
                continue  # already removed before this tick
            present[k, i] = True
            if idx < length:
                pos[k, i] = state["comet_path"][i, idx]
                survives[k, i] = True
            # If idx == length: comet stays put during tick k for collisions, then expires before combat.

    return pos, present, survives


def _verify_shot(src_xy, src_r, tgt_idx, angle, speed, arrive_k, pos, present, radii):
    """True iff launching at `angle` hits `tgt_idx` cleanly on tick `arrive_k`."""
    ca, sa = math.cos(angle), math.sin(angle)
    fx = src_xy[0] + ca * (src_r + LAUNCH_CLEARANCE)
    fy = src_xy[1] + sa * (src_r + LAUNCH_CLEARANCE)
    n = len(radii)

    for k in range(1, arrive_k + 1):
        old_pos = (fx, fy)
        fx += ca * speed
        fy += sa * speed
        new_pos = (fx, fy)

        # Match engine collision priority: planets in list order first, then bounds, then sun.
        for i in range(n):
            if not present[k, i]:
                continue
            p0 = (pos[k - 1, i, 0], pos[k - 1, i, 1])
            p1 = (pos[k, i, 0], pos[k, i, 1])
            if swept_pair_hit(old_pos, new_pos, p0, p1, radii[i]):
                return k == arrive_k and i == tgt_idx

        if not (0.0 <= fx <= BOARD_SIZE and 0.0 <= fy <= BOARD_SIZE):
            return False
        if point_to_segment_distance((CENTER, CENTER), old_pos, new_pos) < SUN_RADIUS:
            return False

    return False


class TargetSolver:
    """Exact orbital intercept solver for a single turn (reuses planet trajectories)."""

    def __init__(self, obs_or_state, max_turns=DEFAULT_MAX_TURNS):
        state = obs_or_state if isinstance(obs_or_state, dict) and "initial_xy" in obs_or_state else make_state_from_obs(obs_or_state)
        self.max_turns = max_turns
        self.radii = state["planets"][:, P_RADIUS].astype(np.float64)
        self.row_of = {int(pid): i for i, pid in enumerate(state["planets"][:, P_ID])}
        self.pos, self.present, self.survives = _precompute_trajectories(state, max_turns)

    def solve(self, src_id, target_id, ships):
        """Find the earliest clean intercept from `src_id` to `target_id` with `ships`.

        Returns (angle_radians, eta_turns), or None if blocked or unreachable within max_turns.
        """
        if ships <= 0 or src_id == target_id:
            return None
        src_idx = self.row_of.get(int(src_id))
        tgt_idx = self.row_of.get(int(target_id))
        if src_idx is None or tgt_idx is None:
            return None

        src_xy = (float(self.pos[0, src_idx, 0]), float(self.pos[0, src_idx, 1]))
        src_r = float(self.radii[src_idx])
        tgt_r = float(self.radii[tgt_idx])
        speed = float(fleet_speed(int(ships)))
        launch_r = src_r + LAUNCH_CLEARANCE

        for k in range(1, self.max_turns + 1):
            if not self.survives[k, tgt_idx]:
                break  # comet left the board (or expires before combat on tick k)

            p0 = self.pos[k - 1, tgt_idx]
            p1 = self.pos[k, tgt_idx]
            d0 = math.hypot(p0[0] - src_xy[0], p0[1] - src_xy[1])
            d1 = math.hypot(p1[0] - src_xy[0], p1[1] - src_xy[1])
            chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])

            d_min = launch_r + (k - 1) * speed
            d_max = launch_r + k * speed
            if min(d0, d1) - chord > d_max + tgt_r or max(d0, d1) + chord < d_min - tgt_r:
                continue

            # Aim at target's end-of-tick center, mid-tick chord, start-of-tick center,
            # plus slight rim offsets in case the centerline grazes the sun or another planet.
            base_angles = [
                math.atan2(p1[1] - src_xy[1], p1[0] - src_xy[0]),
                math.atan2(0.5 * (p0[1] + p1[1]) - src_xy[1], 0.5 * (p0[0] + p1[0]) - src_xy[0]),
                math.atan2(p0[1] - src_xy[1], p0[0] - src_xy[0]),
            ]
            rim = 0.5 * tgt_r / max(d1, 1.0)
            candidates = base_angles + [base_angles[0] + rim, base_angles[0] - rim]

            for angle in candidates:
                if _verify_shot(src_xy, src_r, tgt_idx, angle, speed, k, self.pos, self.present, self.radii):
                    return float(angle), k

        return None


def aim(obs, src_id, target_id, ships, max_turns=DEFAULT_MAX_TURNS):
    """Find (angle_radians, eta_turns) for a clean shot, or None if blocked/unreachable."""
    return TargetSolver(obs, max_turns=max_turns).solve(src_id, target_id, ships)


def resolve_move(obs, src_id, target_id, ships, max_turns=DEFAULT_MAX_TURNS):
    """Convert (src_id, target_id, ships) into a Kaggle move [src_id, angle, ships], or None."""
    hit = aim(obs, src_id, target_id, ships, max_turns=max_turns)
    if hit is None:
        return None
    return [int(src_id), hit[0], int(ships)]
