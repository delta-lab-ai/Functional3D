"""SPlisHSPlasH scene builders, one per branch.

A scene builder turns a body mesh plus settings into the JSON scene the solver
loads, and returns metadata the reward needs (measurement planes, retention
bounds, initial pose).

Conventions shared by every scene:

* DFSPH (``simulationMethod: 4``).
* The mesh frame is Y-up: TRELLIS meshes are rotated to Y-up when exported.
* The float and container builders read their numbers from a ``config``
  dict with ``simulation`` (branch settings), ``paths`` and ``simulation_setup``
  (per-candidate parameters); see ``evaluate.scene_config``.

The everyday-object drop test has no scene here: it runs in MuJoCo
(``phyfuncgen/physics/rigid.py``) and only shares the helpers below.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

AXIS_VECTORS = {
    "+X": np.array([1.0, 0.0, 0.0]),
    "-X": np.array([-1.0, 0.0, 0.0]),
    "+Y": np.array([0.0, 1.0, 0.0]),
    "-Y": np.array([0.0, -1.0, 0.0]),
    "+Z": np.array([0.0, 0.0, 1.0]),
    "-Z": np.array([0.0, 0.0, -1.0]),
}


class NotEvaluable(ValueError):
    """The scene cannot be built for this object at this resolution.

    Raised for object-level reasons (for example a VLM-estimated opening too
    narrow for the SPH particles), never for something the generated sample
    did, so the candidate gets no score instead of a failing one.
    """


def axis_vector(name: str) -> np.ndarray:
    """Unit vector for an axis name such as ``+x`` or ``-Z``."""
    return AXIS_VECTORS[str(name).strip().upper()].copy()


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def compute_initial_translation(
    mesh: trimesh.Trimesh,
    water_surface_y: float,
    waterline_ratio: float,
) -> list[float]:
    bounds = np.asarray(mesh.bounds, dtype=float)
    min_y, max_y = float(bounds[0, 1]), float(bounds[1, 1])
    height = max_y - min_y
    if height <= 0:
        raise ValueError("Mesh has zero vertical height")
    local_waterline_y = min_y + waterline_ratio * height
    return [0.0, float(water_surface_y - local_waterline_y), 0.0]


def build_float_scene(
    proxy_obj: str | Path,
    proxy_mesh: trimesh.Trimesh,
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    sim_cfg = config["simulation"]
    paths_cfg = config["paths"]
    splish_root = Path(paths_cfg["splishsplash_root"]).expanduser().resolve()
    unit_box = splish_root / "data/models/UnitBox.obj"
    if not unit_box.is_file():
        unit_box = splish_root / "build/extern/PositionBasedDynamics/src/Ext_PBD/data/models/cube.obj"
    if not unit_box.is_file():
        raise FileNotFoundError(f"SPlisHSPlasH UnitBox.obj not found: {unit_box}")

    translation = compute_initial_translation(
        proxy_mesh,
        water_surface_y=float(sim_cfg["water_surface_y"]),
        waterline_ratio=float(sim_cfg["waterline_ratio"]),
    )

    bounds = np.asarray(proxy_mesh.bounds, dtype=float) + np.asarray(translation, dtype=float)
    min_corner, max_corner = bounds
    margin = float(sim_cfg["water_margin_m"])
    water_y = float(sim_cfg["water_surface_y"])
    water_depth = float(sim_cfg["water_depth_m"])
    if water_depth <= 0:
        raise ValueError(f"water_depth_m must be positive, got {water_depth}")
    water_min = [
        float(min_corner[0] - margin),
        float(water_y - water_depth),
        float(min_corner[2] - margin),
    ]
    water_max = [
        float(max_corner[0] + margin),
        water_y,
        float(max_corner[2] + margin),
    ]

    wall_margin = float(sim_cfg["tank_wall_margin_m"])
    tank_min = [
        water_min[0] - wall_margin,
        water_min[1] - wall_margin,
        water_min[2] - wall_margin,
    ]
    tank_max = [
        water_max[0] + wall_margin,
        max(float(max_corner[1] + wall_margin), water_max[1] + wall_margin),
        water_max[2] + wall_margin,
    ]
    tank_center = ((np.asarray(tank_min) + np.asarray(tank_max)) * 0.5).tolist()
    tank_scale = (np.asarray(tank_max) - np.asarray(tank_min)).tolist()

    scene = {
        "Configuration": {
            "timeStepSize": float(sim_cfg["time_step_size"]),
            "numberOfStepsPerRenderUpdate": 1,
            "particleRadius": float(sim_cfg["particle_radius"]),
            "simulationMethod": int(sim_cfg["simulation_method"]),
            "gravitation": [0.0, -9.81, 0.0],
            "cflMethod": int(sim_cfg["cfl_method"]),
            "cflFactor": 0.5,
            "cflMaxTimeStepSize": float(sim_cfg["time_step_size"]),
            "boundaryHandlingMethod": int(sim_cfg["boundary_handling_method"]),
            "DFSPH": {
                "minIterations": 2,
                "maxIterations": 100,
                "maxError": 0.01,
                "maxIterationsV": 100,
                "maxErrorV": 0.1,
                "enableDivergenceSolver": True,
            },
        },
        "Materials": [
            {
                "id": "Fluid",
                "density0": 1000,
                "viscosityMethod": 1,
                "colorMapType": 1,
                "Standard viscosity": {"viscosity": float(sim_cfg.get("viscosity", 0.01))},
            }
        ],
        "Simulation": {
            "timeStepSize": float(sim_cfg["time_step_size"]),
            "maxIter": 5,
            "maxIterVel": 5,
            "velocityUpdateMethod": 0,
            "contactTolerance": 0.05,
            "contactStiffnessRigidBody": 1.0,
            "contactStiffnessParticleRigidBody": 100.0,
        },
        "RigidBodies": [
            {
                "id": 1,
                "geometryFile": str(unit_box),
                "translation": tank_center,
                "rotationAxis": [1, 0, 0],
                "rotationAngle": 0.0,
                "scale": tank_scale,
                "color": [0.4, 0.4, 0.4, 1.0],
                "isDynamic": False,
                "restitution": 0.2,
                "friction": 0.2,
                "collisionObjectType": 2,
                "collisionObjectScale": tank_scale,
                "testMesh": 1,
                "isWall": True,
                "invertSDF": True,
                "mapInvert": True,
                "mapThickness": 0.0,
                "mapResolution": [40, 30, 40],
            },
            {
                "id": 2,
                "geometryFile": str(proxy_obj),
                "isDynamic": True,
                "density": float(sim_cfg["density_kg_m3"]),
                "translation": translation,
                "rotationAxis": [1, 0, 0],
                "rotationAngle": 0.0,
                "scale": [1.0, 1.0, 1.0],
                "velocity": [0.0, 0.0, 0.0],
                "restitution": 0.2,
                "friction": 0.2,
                "color": [0.8, 0.35, 0.25, 1.0],
                "collisionObjectType": 2,
                "collisionObjectScale": [1.0, 1.0, 1.0],
                "testMesh": 1,
                "isWall": False,
                "mapInvert": False,
                "mapThickness": 0.0,
                "mapResolution": [40, 40, 40],
            },
        ],
        "FluidBlocks": [
            {
                "id": "Fluid",
                "denseMode": 0,
                "start": water_min,
                "end": water_max,
            }
        ],
    }

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_path = output_dir / "ship_scene.json"
    with open(scene_path, "w", encoding="utf-8") as f:
        json.dump(scene, f, indent=2)

    metadata = {
        "scene_path": str(scene_path),
        "ship_initial_translation": translation,
        "ship_initial_world_bounds": bounds.tolist(),
        "water_initialization": "continuous_bottom_to_waterline",
        "water_surface_y": water_y,
        "water_depth_m": water_depth,
        "water_margin_m": margin,
        "waterline_ratio": float(sim_cfg["waterline_ratio"]),
        "viscosity": float(sim_cfg.get("viscosity", 0.01)),
        "water_min": water_min,
        "water_max": water_max,
        "tank_min": tank_min,
        "tank_max": tank_max,
        "tank_center": tank_center,
        "tank_scale": tank_scale,
    }
    return {"scene": scene, "scene_path": scene_path, "metadata": metadata}


def _branch_parameters(config: dict[str, Any]) -> dict[str, Any]:
    setup = config.get("simulation_setup") or {}
    if not isinstance(setup, dict):
        return {}
    params = setup.get("parameters") or {}
    return params if isinstance(params, dict) else {}


def axis_angle_matrix(axis: list[float], angle_rad: float) -> np.ndarray:
    axis_np = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis_np))
    if norm <= 0.0 or abs(angle_rad) <= 0.0:
        return np.eye(3)
    x, y, z = axis_np / norm
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    one_c = 1.0 - c
    return np.asarray(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=float,
    )


def axis_angle_quaternion_xyzw(axis: list[float], angle_rad: float) -> list[float]:
    axis_np = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis_np))
    if norm <= 0.0 or abs(angle_rad) <= 0.0:
        return [0.0, 0.0, 0.0, 1.0]
    axis_np = axis_np / norm
    half = 0.5 * float(angle_rad)
    xyz = axis_np * math.sin(half)
    return [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(math.cos(half))]


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError(f"Cannot normalize zero vector: {vec}")
    return vec / norm


def _axis_angle_from_x(direction: np.ndarray) -> tuple[list[float], float]:
    """Return axis-angle rotating emitter local +X to direction."""
    source = np.array([1.0, 0.0, 0.0], dtype=float)
    target = _normalize(direction)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return [1.0, 0.0, 0.0], 0.0
    if dot < -1.0 + 1e-8:
        return [0.0, 1.0, 0.0], math.pi
    axis = _normalize(np.cross(source, target))
    return axis.tolist(), float(math.acos(dot))


def _orthonormal_tangent_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normal = _normalize(normal)
    reference = np.array([0.0, 1.0, 0.0], dtype=float)
    if abs(float(np.dot(reference, normal))) > 0.9:
        reference = np.array([0.0, 0.0, 1.0], dtype=float)
    axis_a = _normalize(np.cross(normal, reference))
    axis_b = _normalize(np.cross(normal, axis_a))
    return axis_a, axis_b


def _projected_extent(bounds: np.ndarray, axis: np.ndarray) -> float:
    corners = np.asarray(trimesh.bounds.corners(bounds), dtype=float)
    values = corners @ _normalize(axis)
    return float(values.max() - values.min())


def _face_center(bounds: np.ndarray, normal: np.ndarray) -> np.ndarray:
    corners = np.asarray(trimesh.bounds.corners(bounds), dtype=float)
    values = corners @ _normalize(normal)
    face_value = float(values.max())
    center = bounds.mean(axis=0)
    return center + (face_value - float(center @ _normalize(normal))) * _normalize(normal)


def _axis_aligned_cylinder_blocks(
    *,
    block_id: str,
    column_min: np.ndarray,
    column_max: np.ndarray,
    tangent_a: np.ndarray,
    tangent_b: np.ndarray,
    radius: float,
    particle_radius: float,
) -> list[dict[str, Any]]:
    """Approximate a circular water column with thin axis-aligned fluid blocks."""
    # SPlisHSPlasH marks a FluidBlock empty unless every dimension spans
    # roughly three particle diameters after rounding. Keep cylinder slabs
    # deliberately coarse so each slab actually seeds particles.
    min_block_thickness = max(6.0 * particle_radius, 1e-6)
    num_slices = max(1, int(math.floor((2.0 * radius) / min_block_thickness)))
    slice_thickness = (2.0 * radius) / num_slices
    blocks: list[dict[str, Any]] = []
    base_min = np.minimum(column_min, column_max)
    base_max = np.maximum(column_min, column_max)
    abs_a = np.abs(tangent_a)
    abs_b = np.abs(tangent_b)
    for index in range(num_slices):
        offset_b = -radius + (index + 0.5) * slice_thickness
        half_b = 0.5 * slice_thickness
        half_a = math.sqrt(max(radius * radius - offset_b * offset_b, 0.0))
        slice_center_shift = tangent_b * offset_b
        start = np.minimum(base_min + slice_center_shift, base_max + slice_center_shift)
        end = np.maximum(base_min + slice_center_shift, base_max + slice_center_shift)
        start = start - abs_a * half_a - abs_b * half_b
        end = end + abs_a * half_a + abs_b * half_b
        blocks.append(
            {
                "id": block_id,
                "denseMode": 0,
                "start": start.tolist(),
                "end": end.tolist(),
            }
        )
    return blocks


def opening_axis_from_setup(config: dict[str, Any]) -> str:
    setup = config.get("simulation_setup") or {}
    params = _branch_parameters(config)
    for key in ("opening_direction", "opening_axis"):
        value = str(params.get(key, "")).strip()
        if value in AXIS_VECTORS:
            return value
    value = str(setup.get("opening_direction", "")).strip()
    if value in AXIS_VECTORS:
        return value
    value = str(config.get("vlm_decision", {}).get("up_axis", "")).strip()
    if value in AXIS_VECTORS:
        return value
    raise ValueError("Container opening direction is unknown. Re-run VLM or provide simulation_setup.parameters.opening_direction.")


def build_container_scene(
    proxy_obj: str | Path,
    proxy_mesh: trimesh.Trimesh,
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    sim_cfg = config["simulation"]
    paths_cfg = config["paths"]
    splish_root = Path(paths_cfg["splishsplash_root"]).expanduser().resolve()
    unit_box = splish_root / "data/models/UnitBox.obj"
    if not unit_box.exists():
        unit_box = splish_root / "build/extern/PositionBasedDynamics/src/Ext_PBD/data/models/cube.obj"
    if not unit_box.exists():
        raise FileNotFoundError(f"SPlisHSPlasH unit-box boundary mesh not found under {splish_root}")

    particle_radius = float(sim_cfg["particle_radius"])
    params = _branch_parameters(config)
    opening_axis = opening_axis_from_setup(config)
    opening_normal = AXIS_VECTORS[opening_axis]
    inflow_direction = -opening_normal
    tangent_a, tangent_b = _orthonormal_tangent_axes(opening_normal)

    bounds = np.asarray(proxy_mesh.bounds, dtype=float)
    bottom_clearance = _as_float(params.get("bottom_clearance_particle_radii"), 4.0) * particle_radius
    translation = np.zeros(3, dtype=float)
    translation[1] = -float(bounds[0, 1]) + bottom_clearance
    solid_bounds = bounds + translation
    solid_min, solid_max = solid_bounds
    solid_size = np.maximum(solid_max - solid_min, 1e-6)

    face_center = _face_center(solid_bounds, opening_normal)
    opening_extent_a = _projected_extent(solid_bounds, tangent_a)
    opening_extent_b = _projected_extent(solid_bounds, tangent_b)
    water_source_mode = str(params.get("water_source_mode", "emitter")).strip().lower()
    if water_source_mode not in {"emitter", "initial_column"}:
        raise ValueError(f"Unsupported container water_source_mode={water_source_mode!r}")
    center_offset_u = float(np.clip(_as_float(params.get("opening_center_u"), 0.0), -0.45, 0.45))
    center_offset_v = float(np.clip(_as_float(params.get("opening_center_v"), 0.0), -0.45, 0.45))
    source_center = (
        face_center
        + tangent_a * center_offset_u * opening_extent_a
        + tangent_b * center_offset_v * opening_extent_b
    )
    if water_source_mode == "initial_column":
        fill_ratio_a = float(np.clip(_as_float(params.get("water_column_extent_a_ratio"), _as_float(params.get("water_column_diameter_ratio"), 0.45)), 0.1, 0.9))
        fill_ratio_b = float(np.clip(_as_float(params.get("water_column_extent_b_ratio"), _as_float(params.get("water_column_diameter_ratio"), 0.45)), 0.1, 0.9))
    else:
        fill_ratio_a = float(np.clip(_as_float(params.get("inflow_opening_fill_ratio"), 0.55), 0.1, 0.9))
        fill_ratio_b = fill_ratio_a
    min_seed_extent = 8.0 * particle_radius
    inflow_extent_a = max(min_seed_extent, opening_extent_a * fill_ratio_a)
    inflow_extent_b = max(min_seed_extent, opening_extent_b * fill_ratio_b)
    max_extent_a = opening_extent_a * (1.0 - 2.0 * abs(center_offset_u))
    max_extent_b = opening_extent_b * (1.0 - 2.0 * abs(center_offset_v))
    max_extent_a = max(0.0, max_extent_a)
    max_extent_b = max(0.0, max_extent_b)
    if max_extent_a < min_seed_extent or max_extent_b < min_seed_extent:
        raise NotEvaluable(
            "VLM opening placement leaves too little room for a stable SPH water column. "
            f"required_min_extent={min_seed_extent:.4f} "
            f"available=({max_extent_a:.4f}, {max_extent_b:.4f})"
        )
    inflow_extent_a = min(inflow_extent_a, max_extent_a)
    inflow_extent_b = min(inflow_extent_b, max_extent_b)
    emitter_width = max(1, _as_int(math.floor(inflow_extent_a / (2.0 * particle_radius)), 1))
    emitter_height = max(1, _as_int(math.floor(inflow_extent_b / (2.0 * particle_radius)), 1))
    actual_inflow_extent_a = emitter_width * 2.0 * particle_radius
    actual_inflow_extent_b = emitter_height * 2.0 * particle_radius
    if actual_inflow_extent_a > opening_extent_a + 1e-8 or actual_inflow_extent_b > opening_extent_b + 1e-8:
        raise ValueError(
            "Computed inflow footprint exceeds container opening bbox projection. "
            f"opening=({opening_extent_a:.4f}, {opening_extent_b:.4f}) "
            f"inflow=({actual_inflow_extent_a:.4f}, {actual_inflow_extent_b:.4f})"
        )

    emitter_offset = _as_float(params.get("emitter_offset_particle_radii"), 3.0) * particle_radius
    emitter_translation = source_center + opening_normal * emitter_offset
    emitter_velocity = _as_float(params.get("inflow_velocity_m_per_s"), 1.0)
    emit_end_time = _as_float(params.get("emit_end_time_s"), 0.6)
    max_emitter_particles = _as_int(params.get("max_emitter_particles"), 50000)
    emitter_axis, emitter_angle = _axis_angle_from_x(inflow_direction)

    tank_padding = _as_float(params.get("tank_padding_particle_radii"), 6.0) * particle_radius
    column_bottom_offset = _as_float(params.get("water_column_bottom_offset_particle_radii"), 1.5) * particle_radius
    column_height = max(
        2.0 * particle_radius,
        _as_float(params.get("water_column_height_object_ratio"), 0.35) * float(solid_size.max()),
    )
    column_near_face = source_center + opening_normal * column_bottom_offset
    column_far_face = column_near_face + opening_normal * column_height
    column_min = np.minimum(column_near_face, column_far_face)
    column_max = np.maximum(column_near_face, column_far_face)
    column_half_a = actual_inflow_extent_a * 0.5
    column_half_b = actual_inflow_extent_b * 0.5
    water_column_shape = str(params.get("water_column_shape", "box")).strip().lower()
    if water_column_shape not in {"box", "cuboid", "rectangle", "rectangular", "cylinder"}:
        water_column_shape = "box"
    column_radius = min(column_half_a, column_half_b)
    column_start = (
        column_min
        - np.abs(tangent_a) * column_half_a
        - np.abs(tangent_b) * column_half_b
    )
    column_end = (
        column_max
        + np.abs(tangent_a) * column_half_a
        + np.abs(tangent_b) * column_half_b
    )
    emitter_path_end = emitter_translation + inflow_direction * max(emitter_velocity * emit_end_time, 2.0 * particle_radius)
    all_points = np.vstack(
        [
            solid_min,
            solid_max,
            emitter_translation - abs(actual_inflow_extent_a) * 0.5 * np.abs(tangent_a) - abs(actual_inflow_extent_b) * 0.5 * np.abs(tangent_b),
            emitter_translation + abs(actual_inflow_extent_a) * 0.5 * np.abs(tangent_a) + abs(actual_inflow_extent_b) * 0.5 * np.abs(tangent_b),
            emitter_path_end,
            column_start,
            column_end,
        ]
    )
    tank_min = all_points.min(axis=0) - tank_padding
    tank_max = all_points.max(axis=0) + tank_padding
    tank_min[1] = min(tank_min[1], 0.0)
    tank_center = ((tank_min + tank_max) * 0.5).tolist()
    tank_scale = np.maximum(tank_max - tank_min, 4.0 * particle_radius).tolist()

    if water_source_mode == "initial_column":
        emitters: list[dict[str, Any]] = []
        if water_column_shape == "cylinder":
            fluid_blocks = _axis_aligned_cylinder_blocks(
                block_id="Fluid",
                column_min=column_min,
                column_max=column_max,
                tangent_a=tangent_a,
                tangent_b=tangent_b,
                radius=column_radius,
                particle_radius=particle_radius,
            )
        else:
            fluid_blocks = [
                {
                    "id": "Fluid",
                    "denseMode": 0,
                    "start": column_start.tolist(),
                    "end": column_end.tolist(),
                }
            ]
    else:
        tiny_block_min = (emitter_translation - opening_normal * particle_radius * 0.5).tolist()
        tiny_block_max = (emitter_translation + opening_normal * particle_radius * 0.5).tolist()
        emitters = [
            {
                "id": "Fluid",
                "width": emitter_width,
                "height": emitter_height,
                "translation": emitter_translation.tolist(),
                "rotationAxis": emitter_axis,
                "rotationAngle": emitter_angle,
                "velocity": emitter_velocity,
                "type": 0,
                "emitStartTime": 0.0,
                "emitEndTime": emit_end_time,
            }
        ]
        fluid_blocks = [
            {
                "id": "Fluid",
                "denseMode": 0,
                "start": tiny_block_min,
                "end": tiny_block_max,
            }
        ]

    scene = {
        "Configuration": {
            "timeStepSize": float(sim_cfg["time_step_size"]),
            "numberOfStepsPerRenderUpdate": 1,
            "particleRadius": particle_radius,
            "simulationMethod": int(sim_cfg["simulation_method"]),
            "gravitation": [0.0, -9.81, 0.0],
            "cflMethod": int(sim_cfg["cfl_method"]),
            "cflFactor": 0.5,
            "cflMaxTimeStepSize": float(sim_cfg["time_step_size"]),
            "boundaryHandlingMethod": int(sim_cfg["boundary_handling_method"]),
            "DFSPH": {
                "minIterations": 2,
                "maxIterations": 100,
                "maxError": 0.01,
                "maxIterationsV": 100,
                "maxErrorV": 0.1,
                "enableDivergenceSolver": True,
            },
        },
        "Materials": [
            {
                "id": "Fluid",
                "density0": 1000,
                "maxEmitterParticles": max_emitter_particles,
                "emitterReuseParticles": False,
                "emitterBoxMin": tank_min.tolist(),
                "emitterBoxMax": tank_max.tolist(),
                "viscosityMethod": 1,
                "colorMapType": 1,
                "Standard viscosity": {"viscosity": 0.01},
            }
        ],
        "Simulation": {
            "timeStepSize": float(sim_cfg["time_step_size"]),
            "maxIter": 5,
            "maxIterVel": 5,
            "velocityUpdateMethod": 0,
            "contactTolerance": 0.05,
            "contactStiffnessRigidBody": 1.0,
            "contactStiffnessParticleRigidBody": 100.0,
        },
        "RigidBodies": [
            {
                "id": 1,
                "geometryFile": str(unit_box),
                "translation": tank_center,
                "rotationAxis": [1, 0, 0],
                "rotationAngle": 0.0,
                "scale": tank_scale,
                "color": [0.4, 0.4, 0.4, 1.0],
                "isDynamic": False,
                "restitution": 0.2,
                "friction": 0.2,
                "collisionObjectType": 2,
                "collisionObjectScale": tank_scale,
                "testMesh": 1,
                "isWall": True,
                "invertSDF": True,
                "mapInvert": True,
                "mapThickness": 0.0,
                "mapResolution": [40, 40, 40],
            },
            {
                "id": 2,
                "geometryFile": str(proxy_obj),
                "isDynamic": False,
                "translation": translation.tolist(),
                "rotationAxis": [1, 0, 0],
                "rotationAngle": 0.0,
                "scale": [1.0, 1.0, 1.0],
                "restitution": 0.2,
                "friction": 0.2,
                "color": [0.8, 0.35, 0.25, 1.0],
                "collisionObjectType": 2,
                "collisionObjectScale": [1.0, 1.0, 1.0],
                "testMesh": 1,
                "isWall": False,
                "mapInvert": False,
                "mapThickness": 0.0,
                "mapResolution": [50, 50, 50],
            },
        ],
        "Emitters": emitters,
        "FluidBlocks": fluid_blocks,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_path = output_dir / "vlm_container_scene.json"
    with open(scene_path, "w", encoding="utf-8") as handle:
        json.dump(scene, handle, indent=2)

    retention_min = solid_min.copy()
    retention_max = solid_max.copy()
    retention_min -= particle_radius
    retention_max += particle_radius
    leak_floor_y = float(solid_min[1] - 2.0 * particle_radius)

    metadata = {
        "scene_path": str(scene_path),
        "container_initial_translation": translation.tolist(),
        "container_initial_world_bounds": solid_bounds.tolist(),
        "opening_axis": opening_axis,
        "opening_normal": opening_normal.tolist(),
        "inflow_direction": inflow_direction.tolist(),
        "water_source_mode": water_source_mode,
        "water_column_shape": "cylinder_approx_fluid_blocks" if water_column_shape == "cylinder" else "box_fluid_block",
        "water_column_num_blocks": len(fluid_blocks),
        "opening_center_u": center_offset_u,
        "opening_center_v": center_offset_v,
        "inflow_limited_to_opening": True,
        "opening_projected_extent": [opening_extent_a, opening_extent_b],
        "inflow_projected_extent": [actual_inflow_extent_a, actual_inflow_extent_b],
        "emitter_width_particles": emitter_width,
        "emitter_height_particles": emitter_height,
        "emitter_translation": emitter_translation.tolist(),
        "emitter_velocity_m_per_s": emitter_velocity,
        "emit_end_time_s": emit_end_time,
        "water_column_start": column_start.tolist(),
        "water_column_end": column_end.tolist(),
        "water_column_radius_m": float(column_radius),
        "water_column_height_m": float(column_height),
        "retention_bounds_min": retention_min.tolist(),
        "retention_bounds_max": retention_max.tolist(),
        "leak_floor_y": leak_floor_y,
        "tank_min": tank_min.tolist(),
        "tank_max": tank_max.tolist(),
        "tank_center": tank_center,
        "tank_scale": tank_scale,
        "container_affordance": config.get("vlm_simulation_settings", {}).get("container_affordance"),
        "simulation_setup": config.get("simulation_setup", {}),
        "parameter_source": "vlm_simulation_setup.parameters_with_bbox_derived_missing_values",
    }
    return {"scene": scene, "scene_path": scene_path, "metadata": metadata}


def build_pipe_scene(
    *,
    body_obj: str | Path,
    domain_bounds: np.ndarray,
    openings: dict[str, Any],
    flow_direction: np.ndarray,
    output_dir: str | Path,
    inflow_velocity_m_s: float,
    fluid_density_kg_m3: float,
    particle_radius_m: float,
    time_step_size_s: float,
    viscosity: float,
    steps: int,
    boundary_handling_method: int,
    volume_map_cell_m: float,
    max_emitter_width_particles: int,
    gravity_along_flow: bool,
) -> dict[str, Any]:
    """Fixed pipe with an emitter aimed into its inlet.

    The emitter is a square of particles inscribed in the inlet, placed upstream
    of it, and stays on for the whole run.  With ``gravity_along_flow`` gravity
    points along ``flow_direction`` (inlet to outlet), which gives a horizontal
    pipe a driving force.  The time step is fixed, so the step budget is
    simulated time.  ``domain_bounds`` are those of the uncut pipe: particles
    leaving the padded domain are recycled by the emitter.
    """
    inlet = openings["inlet"]
    inlet_center = np.asarray(inlet["center"], dtype=float)
    inlet_direction = _normalize(np.asarray(inlet["normal"], dtype=float))
    length = float(np.linalg.norm(np.asarray(openings["outlet"]["center"], dtype=float) - inlet_center))
    radius = max(float(inlet["equivalent_radius"]), 2.5 * particle_radius_m)
    emitter_center = inlet_center - inlet_direction * max(3.0 * particle_radius_m, 0.12 * length)
    emitter_axis, emitter_angle = _axis_angle_from_x(inlet_direction)
    emitter_side = 0.9 * math.sqrt(2.0) * radius
    emitter_width = max(2, int(math.floor(emitter_side / (2.0 * particle_radius_m))))
    emitter_width = min(emitter_width, int(max_emitter_width_particles))

    bounds = np.asarray(domain_bounds, dtype=float)
    map_resolution = np.clip(np.ceil((bounds[1] - bounds[0]) / float(volume_map_cell_m)), 20, 120)
    margin = max(0.35 * float(np.max(bounds[1] - bounds[0])), 8.0 * particle_radius_m)
    domain_min = np.minimum(bounds[0] - margin, emitter_center - margin)
    domain_max = np.maximum(bounds[1] + margin, emitter_center + margin)
    max_particles = max(15000, int(2.0 * steps * emitter_width * emitter_width))
    seed_min = emitter_center - inlet_direction * particle_radius_m
    seed_max = emitter_center + inlet_direction * particle_radius_m
    gravitation = (np.asarray(flow_direction, dtype=float) * 9.81).tolist() if gravity_along_flow else [0.0, 0.0, 0.0]

    scene = {
        "Configuration": {
            "timeStepSize": float(time_step_size_s), "numberOfStepsPerRenderUpdate": 1,
            "particleRadius": float(particle_radius_m), "simulationMethod": 4,
            "gravitation": gravitation,
            "cflMethod": 0, "cflFactor": 0.25, "cflMaxTimeStepSize": float(time_step_size_s),
            "boundaryHandlingMethod": int(boundary_handling_method),
            "DFSPH": {"minIterations": 2, "maxIterations": 100, "maxError": 0.01,
                      "maxIterationsV": 100, "maxErrorV": 0.1, "enableDivergenceSolver": True},
        },
        "Materials": [{
            "id": "Fluid", "density0": float(fluid_density_kg_m3),
            "maxEmitterParticles": int(max_particles), "emitterReuseParticles": True,
            "emitterBoxMin": domain_min.tolist(), "emitterBoxMax": domain_max.tolist(),
            "viscosityMethod": 1, "colorMapType": 1,
            "Standard viscosity": {"viscosity": float(viscosity)},
        }],
        "Simulation": {"timeStepSize": float(time_step_size_s), "maxIter": 5, "maxIterVel": 5,
                       "velocityUpdateMethod": 0},
        "RigidBodies": [{
            "id": 1, "geometryFile": str(Path(body_obj).expanduser().resolve()), "isDynamic": False,
            "translation": [0.0, 0.0, 0.0], "rotationAxis": [1.0, 0.0, 0.0], "rotationAngle": 0.0,
            "scale": [1.0, 1.0, 1.0], "restitution": 0.0, "friction": 0.05,
            "collisionObjectType": 2, "collisionObjectScale": [1.0, 1.0, 1.0], "testMesh": 1,
            "isWall": False, "mapInvert": False, "mapThickness": 0.0,
            "mapResolution": [int(n) for n in map_resolution],
        }],
        "Emitters": [{
            "id": "Fluid", "width": int(emitter_width), "height": int(emitter_width),
            "translation": emitter_center.tolist(), "rotationAxis": emitter_axis,
            "rotationAngle": emitter_angle, "velocity": float(inflow_velocity_m_s), "type": 0,
            "emitStartTime": 0.0, "emitEndTime": float(steps * time_step_size_s),
        }],
        "FluidBlocks": [{"id": "Fluid", "denseMode": 0,
                         "start": np.minimum(seed_min, seed_max).tolist(),
                         "end": np.maximum(seed_min, seed_max).tolist(),
                         "initialVelocity": (inlet_direction * inflow_velocity_m_s).tolist()}],
    }
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_path = output_dir / "pipe_flow_scene.json"
    scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
    metadata = {
        "scene_path": str(scene_path),
        "emitter_center": emitter_center.tolist(),
        "emitter_width_particles": int(emitter_width),
        "gravitation": gravitation,
        "domain_min": domain_min.tolist(), "domain_max": domain_max.tolist(),
    }
    return {"scene": scene, "scene_path": scene_path, "metadata": metadata}
