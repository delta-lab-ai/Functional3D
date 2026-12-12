"""Everyday object: static stability.  Drop test of the convex hull in MuJoCo.

The body is the convex hull that ``mesh.prepare_body`` exported.  It is released in the
tilted pose of the candidate's settings (``simulation_setup.parameters``: tilt axis, tilt
angle and release height) above an infinite ground plane and simulated as one free rigid
body.  The poses go to ``rewards.pose_reward``, like those of a floating vessel.

MuJoCo runs in a subprocess (``mujoco_drop_runner.py``) under the interpreter named by
``branches.static_stability.mujoco_python``, so the training environment itself does not
need the ``mujoco`` package; without the key the current interpreter is used.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from phyfuncgen.physics import scenes

RUNNER = Path(__file__).with_name("mujoco_drop_runner.py")
GROUND_HALF_EXTENT_M = 5.0          # nominal ground rectangle written to the metadata for renderers; the plane is infinite


def drop_test(body_obj: str | Path, branch_cfg: dict[str, Any], config: dict[str, Any], output_dir: str | Path,
              frame_every: int = 0) -> dict[str, Any]:
    """Run the drop test; returns ``{"poses": [...], "metadata": {...}, "diagnostics": {...}}``.

    ``config`` is ``evaluate.scene_config``; the release parameters are in ``simulation_setup.parameters``."""
    params = scenes._branch_parameters(config)
    particle_radius = float(branch_cfg["particle_radius"])
    release_radii = scenes._as_float(params.get("release_height_particle_radii"), 5.0)
    release_height = max(release_radii * particle_radius, 0.0)
    angle_deg = scenes._as_float(params.get("initial_tilt_angle_deg"), 0.0)
    axis = params.get("initial_tilt_axis") or [1.0, 0.0, 0.0]
    if not isinstance(axis, list) or len(axis) != 3:
        axis = [1.0, 0.0, 0.0]
    axis = [float(v) for v in axis]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = {"body_obj": str(body_obj), "tilt_axis": axis, "tilt_angle_deg": angle_deg, "release_height_m": release_height,
            "density": float(branch_cfg["density_kg_m3"]), "friction": float(branch_cfg.get("friction", 0.8)),
            "time_step": float(branch_cfg["time_step_size"]), "steps": int(branch_cfg["steps"]), "frame_every": int(frame_every)}
    spec_path, result_path = output_dir / "mujoco_drop_spec.json", output_dir / "mujoco_drop_result.json"
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    python = str(branch_cfg.get("mujoco_python") or sys.executable)
    done = subprocess.run([python, str(RUNNER), str(spec_path), str(result_path)], capture_output=True, text=True, timeout=600)
    if done.returncode != 0 or not result_path.exists():
        raise RuntimeError(f"MuJoCo drop test failed (exit {done.returncode}): {done.stderr.strip()[-600:]}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    angle_rad = math.radians(angle_deg)
    metadata = {
        "engine": "mujoco",
        "object_initial_translation": result["object_initial_translation"],
        "object_initial_rotation_axis": axis,
        "object_initial_rotation_angle_rad": angle_rad,
        "object_initial_rotation_angle_deg": angle_deg,
        "object_initial_quaternion_xyzw": scenes.axis_angle_quaternion_xyzw(axis, angle_rad),
        "floor_y": 0.0,
        "release_height_particle_radii": release_radii,
        "release_height_m": release_height,
        "ground_min": [-GROUND_HALF_EXTENT_M, -0.08, -GROUND_HALF_EXTENT_M],
        "ground_max": [GROUND_HALF_EXTENT_M, 0.0, GROUND_HALF_EXTENT_M],
        "simulation_setup": config.get("simulation_setup", {}),
        "boundary_rule": "infinite ground plane at y = 0; the tilted hull's lowest point starts release_height_m above it",
        "spec": spec,
    }
    return {"poses": result["poses"], "metadata": metadata, "diagnostics": result["diagnostics"]}
