"""Reward functions, one physical quantity per functional prior.

=====================  ================================================================
category               reward r in [0, 1]
=====================  ================================================================
container              fraction of the fluid retained inside the container
floating_object        g(final tilt of the up axis)                       (vessel)
pipe_or_tube           mean passage fraction over the scored planes
stable_object          g(final tilt of the up axis)                       (everyday object)
wind_drag_airplane     clip(C_L / 0.1)
wind_drag_vehicle      0.5 clip(1 - C_D / 1.2) + 0.5 clip(C_DF / 0.2)
=====================  ================================================================

Every function returns ``{"score": r, "raw_metrics": {...}}``.  Training turns
``score`` into the binary reward y (``phyfuncgen/training/dataset.py``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _result(score: float, raw_metrics: dict[str, Any]) -> dict[str, Any]:
    return {"score": clamp01(score), "raw_metrics": raw_metrics}


# ---------------------------------------------------------------------------
# floating_object and stable_object: tilt only
# ---------------------------------------------------------------------------

def quat_xyzw_to_matrix(q: Any) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    norm = float(np.linalg.norm(q))
    if norm == 0.0:
        return np.eye(3)
    x, y, z, w = q / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def tilt_deg(first_quaternion: Any, final_quaternion: Any, initial_rotation: np.ndarray) -> float:
    """Angle between the object's up axis and world up at the end, in [0, 180].

    The solver reports a body's orientation in its principal-axes frame, which
    is an arbitrary rotation away from the mesh frame, so a single quaternion
    says nothing about uprightness.  The rotation *since release* does:
    ``R_final @ R_first.T``.  Composing it with the rotation the scene applied
    at release (identity for a floating body, the initial tilt for a dropped
    one) gives the object's rotation away from its rest pose, the mesh as
    generated with +Y up.  Yaw about the vertical leaves the angle unchanged.
    """
    since_release = quat_xyzw_to_matrix(final_quaternion) @ quat_xyzw_to_matrix(first_quaternion).T
    up_y = float((since_release @ np.asarray(initial_rotation, dtype=float))[1, 1])
    return float(math.degrees(math.acos(max(-1.0, min(1.0, up_y)))))


def tilt_score(tilt: float, capsize_deg: float, zero_deg: float) -> float:
    """Upright maps to [0.2, 1.0]; past the capsize angle to [0.0, 0.2].

    The reward is 1 for an upright body and 0.2 at the capsize angle; past it the
    reward decreases slowly to 0 so that capsized geometries remain distinguishable.
    """
    capsize_deg = max(float(capsize_deg), 1e-6)
    zero_deg = max(float(zero_deg), capsize_deg + 1e-6)
    if tilt < capsize_deg:
        return 0.2 + 0.8 * (1.0 - tilt / capsize_deg)
    return 0.2 * clamp01(1.0 - (tilt - capsize_deg) / (zero_deg - capsize_deg))


def pose_reward(poses: list[dict[str, Any]], initial_rotation: np.ndarray,
                reward_cfg: dict[str, Any]) -> dict[str, Any]:
    """Score how upright the body ends.  ``poses[0]`` is the pose after step one."""
    first, final = poses[0], poses[-1]
    tilt = tilt_deg(first["quaternion_xyzw"], final["quaternion_xyzw"], initial_rotation)
    pose_cfg = reward_cfg["pose"]
    capsize = float(pose_cfg["capsize_angle_deg"])
    score = tilt_score(tilt, capsize, float(pose_cfg["zero_score_angle_deg"]))
    start = np.asarray(first["position"], dtype=float)
    end = np.asarray(final["position"], dtype=float)
    initial_up_y = float(np.asarray(initial_rotation, dtype=float)[1, 1])
    return _result(score, {
        "final_tilt_deg": tilt,
        "release_tilt_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, initial_up_y))))),
        "capsized": bool(tilt >= capsize),
        "vertical_displacement_m": float(end[1] - start[1]),
        "horizontal_drift_m": float(np.linalg.norm((end - start)[[0, 2]])),
    })


# ---------------------------------------------------------------------------
# container: retention ratio only
# ---------------------------------------------------------------------------

def container_reward(final_positions: np.ndarray, scene_meta: dict[str, Any],
                     reward_cfg: dict[str, Any]) -> dict[str, Any]:
    """Fraction of the water that ends inside the container's bounding box."""
    total = int(len(final_positions))
    minimum = int(reward_cfg["container"]["min_final_particles"])
    if total < minimum:
        return _result(0.0, {"final_particle_count": total,
                             "invalid_reason": "too_few_fluid_particles"})
    lower = np.asarray(scene_meta["retention_bounds_min"], dtype=float)
    upper = np.asarray(scene_meta["retention_bounds_max"], dtype=float)
    inside = np.all((final_positions >= lower) & (final_positions <= upper), axis=1)
    retained = int(np.count_nonzero(inside))
    retention = retained / total
    return _result(retention, {
        "final_particle_count": total,
        "retained_particle_count": retained,
        "water_retention_ratio": retention,
    })


# ---------------------------------------------------------------------------
# pipe_or_tube: crossing ratio at the target plane
# ---------------------------------------------------------------------------

def pipe_reward(history: list[dict[str, Any]], planes: list[dict[str, Any]], target: str,
                transient_fraction: float, reward_cfg: dict[str, Any],
                score_planes: list[str] | None = None) -> dict[str, Any]:
    """Particles crossing a plane per particle crossing the inlet plane.

    Counting starts once the flow has reached the plane (and never before the
    transient has passed), so fluid still in transit is not held against a pipe
    that conducts.  The ratio is reported for every plane; the score is the mean
    ratio over ``score_planes`` (default: the target plane alone), so a pipe that
    conducts half-way earns part of the score instead of none.
    """
    names = [p["name"] for p in planes]
    series = {name: np.asarray([row["crossings"][name] for row in history], dtype=float)
              for name in names}
    transient = int(len(history) * float(transient_fraction))

    def ratio(name: str) -> tuple[float, int, int]:
        arrived = np.flatnonzero(series[name] > 0)
        if len(arrived) == 0:
            return 0.0, 0, int(series["inlet"][transient:].sum())
        start = max(transient, int(arrived[0]))
        entered = int(series["inlet"][start:].sum())
        crossed = int(series[name][start:].sum())
        return (crossed / entered if entered > 0 else 0.0), crossed, entered

    per_plane = {}
    for name in names:
        if name == "inlet":
            continue
        value, crossed, entered = ratio(name)
        per_plane[name] = {"ratio": value, "crossed": crossed, "entered": entered}
    target_ratio = per_plane[target]["ratio"]
    score_planes = list(score_planes or [target])
    score = float(np.mean([per_plane[name]["ratio"] for name in score_planes]))
    return _result(score, {
        "target_plane": target,
        "target_ratio": target_ratio,
        "score_planes": score_planes,
        "plane_ratios": per_plane,
        "inlet_crossings_total": int(series["inlet"].sum()),
    })


# ---------------------------------------------------------------------------
# wind_drag_airplane and wind_drag_vehicle: force coefficients from the wind tunnel
# ---------------------------------------------------------------------------

def airplane_reward(coefficients: dict[str, Any], reward_cfg: dict[str, Any]) -> dict[str, Any]:
    """An airplane is rewarded for lift at the angle of attack of the tunnel:
    ``clip(C_L / lift_coefficient_scale)``, so negative lift scores zero."""
    lift = float(coefficients["lift_coefficient"])
    score = clamp01(lift / float(reward_cfg["airplane"]["lift_coefficient_scale"]))
    return _result(score, dict(coefficients))


def vehicle_reward(coefficients: dict[str, Any], reward_cfg: dict[str, Any]) -> dict[str, Any]:
    """A vehicle is rewarded for low drag, ``clip(1 - C_D / drag_coefficient_scale)``, and for
    downforce, ``clip(C_DF / downforce_coefficient_scale)`` with ``C_DF = -C_L`` on the same
    reference area; the two terms are mixed with ``downforce_weight``."""
    cfg = reward_cfg["vehicle"]
    drag = max(0.0, float(coefficients["drag_coefficient"]))
    downforce = -float(coefficients["lift_coefficient"])
    drag_term = clamp01(1.0 - drag / float(cfg["drag_coefficient_scale"]))
    downforce_term = clamp01(downforce / float(cfg["downforce_coefficient_scale"]))
    weight = float(cfg["downforce_weight"])
    score = (1.0 - weight) * drag_term + weight * downforce_term
    return _result(score, {**coefficients, "downforce_coefficient": downforce,
                           "drag_term": drag_term, "downforce_term": downforce_term})
