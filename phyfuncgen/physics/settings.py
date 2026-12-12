"""Per-candidate simulation settings.

Everything a scene needs that depends on the *object* rather than on the branch:
the initial tilt of an everyday object, the mouth of a container, the heading of
an airplane or a vehicle, the reference mesh of a pipe.  The orchestrator writes
the result next to the candidate and the evaluator reads it back.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from phyfuncgen import categories as cat
from phyfuncgen.data import Condition

_OPPOSITE_AXIS = {"+x": "-x", "-x": "+x", "+y": "-y", "-y": "+y", "+z": "-z", "-z": "+z"}


def static_stability_settings(condition: Condition, branch_cfg: dict[str, Any]) -> dict[str, Any]:
    """Initial tilt derived from a hash of the object id.

    Deterministic on purpose: every sample of an object, in every run, gets the
    same perturbation, while different objects still span the configured range.
    """
    digest = hashlib.sha256(condition.object_id.encode("utf-8")).digest()
    a = int.from_bytes(digest[:8], "big") / float(2 ** 64 - 1)
    b = int.from_bytes(digest[8:16], "big") / float(2 ** 64 - 1)
    low, high = sorted((float(branch_cfg["tilt_min_deg"]), float(branch_cfg["tilt_max_deg"])))
    theta = 2.0 * math.pi * b
    return {"simulation_setup": {"parameters": {
        "floor_y": 0.0,
        "release_height_particle_radii": float(branch_cfg["release_height_particle_radii"]),
        "initial_tilt_axis": [math.cos(theta), 0.0, math.sin(theta)],
        "initial_tilt_angle_deg": low + (high - low) * a,
    }}}


def container_settings(condition: Condition, branch_cfg: dict[str, Any],
                       per_object: dict[str, Any] | None) -> dict[str, Any]:
    """Water column placed over the container's measured opening.

    The opening centre and diameters come from the per-object table (measured on
    the pretrained model's mesh); objects missing from it get a centred opening.
    The column footprint is ``opening diameter x water_column_to_opening_ratio``
    per axis, so it stays inside the rim.  The column height is the curriculum
    knob and always comes from the branch config.
    """
    measured = (per_object or {}).get("sim_parameters") or {}
    opening_direction = str(measured.get("opening_direction") or condition.up_axis or "+Y").upper()
    default_diameter = float(branch_cfg["opening_diameter_bbox_ratio"])
    diameter_x = float(measured.get("opening_diameter_x_bbox_ratio", default_diameter))
    diameter_z = float(measured.get("opening_diameter_z_bbox_ratio", default_diameter))
    fill = float(measured.get("water_column_to_opening_ratio",
                              branch_cfg["water_column_to_opening_ratio"]))
    parameters = {
        "water_source_mode": measured.get("water_source_mode", "initial_column"),
        "water_column_shape": measured.get("water_column_shape", "box"),
        "opening_direction": opening_direction,
        "opening_center_u": float(measured.get("opening_center_u", 0.0)),
        "opening_center_v": float(measured.get("opening_center_v", 0.0)),
        # For a +Y opening the scene's tangent axes are (+X, -Z).
        "water_column_extent_a_ratio": min(max(diameter_x * fill, 0.1), 0.9),
        "water_column_extent_b_ratio": min(max(diameter_z * fill, 0.1), 0.9),
        "water_column_height_object_ratio": float(branch_cfg["water_column_height_object_ratio"]),
        "water_column_bottom_offset_particle_radii": float(
            measured.get("water_column_bottom_offset_particle_radii", 1.5)),
        "bottom_clearance_particle_radii": float(measured.get("bottom_clearance_particle_radii", 4.0)),
        "tank_padding_particle_radii": float(measured.get("tank_padding_particle_radii", 6.0)),
    }
    return {"simulation_setup": {"parameters": parameters},
            "opening_source": "per_object_table" if measured else "centred_fallback"}


def wind_settings(condition: Condition, branch_cfg: dict[str, Any]) -> dict[str, Any]:
    """Wind direction and aerodynamic class.

    ``front_axis`` points toward the nose and the scene takes the direction the
    air travels, so the axis is negated here.  Feeding the nose direction through
    unchanged tests the body tail-first.
    """
    front = condition.front_axis.lower()
    wind_axis = _OPPOSITE_AXIS.get(front, str(branch_cfg["default_wind_axis"]).lower())
    return {"wind_axis": wind_axis, "front_axis": condition.front_axis,
            "object_class": condition.category.object_class}


def build(condition: Condition, branch_cfg: dict[str, Any], per_object: dict[str, Any] | None,
          reference_glb: str | None) -> dict[str, Any]:
    branch = condition.branch
    if branch == cat.BRANCH_STATIC:
        return static_stability_settings(condition, branch_cfg)
    if branch == cat.BRANCH_CONTAINER:
        return container_settings(condition, branch_cfg, per_object)
    if branch == cat.BRANCH_WIND:
        return wind_settings(condition, branch_cfg)
    if branch == cat.BRANCH_PIPE:
        return {"reference_glb": reference_glb}
    return {}
