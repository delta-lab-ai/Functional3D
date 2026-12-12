"""Score one generated mesh under one physics branch.

Run as a subprocess, once per candidate::

    python -m phyfuncgen.evaluate --glb-path candidate.glb --output-dir out/ \\
        --branch pipe_flow --physics-json physics.json --settings-json settings.json

Every branch is the same four steps -- body mesh, scene, solver, reward -- and
ends by writing ``reward.json``, which is the only thing the orchestrator reads.
The container, vessel and pipe run in SPlisHSPlasH, the everyday-object drop
test in MuJoCo and the wind tunnel in XLB.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from phyfuncgen import categories as cat
from phyfuncgen.physics import mesh as meshlib
from phyfuncgen.physics import pipe, rewards, rigid, scenes, solver, xlb_tunnel
from phyfuncgen.utils.io import read_json, write_json


def scene_config(physics: dict[str, Any], branch: str, settings: dict[str, Any]) -> dict[str, Any]:
    """The config shape the float and container scene builders and the drop test read."""
    return {
        "simulation": {**physics["solver"], **physics["branches"][branch]},
        "paths": {"splishsplash_root": str(solver.splishsplash_root(physics["splishsplash_python_lib"]))},
        "simulation_setup": settings.get("simulation_setup", {}),
    }


def _save_frames(frames: list[dict[str, Any]], path: Path) -> None:
    if frames:
        np.savez_compressed(
            path,
            steps=np.asarray([f["step"] for f in frames], dtype=np.int32),
            positions=np.asarray([f["positions"] for f in frames], dtype=object),
        )


def evaluate_pose(branch: str, body: dict[str, Any], physics: dict[str, Any],
                  settings: dict[str, Any], out: Path, frame_every: int) -> dict[str, Any]:
    branch_cfg = physics["branches"][branch]
    if branch == cat.BRANCH_STATIC:
        # Everyday object: rigid-body drop test in MuJoCo (phyfuncgen/physics/rigid.py).
        sim = rigid.drop_test(body["body_obj"], branch_cfg, scene_config(physics, branch, settings), out, frame_every)
        meta = sim["metadata"]
        initial_rotation = scenes.axis_angle_matrix(meta["object_initial_rotation_axis"],
                                                    float(meta["object_initial_rotation_angle_rad"]))
        reward = rewards.pose_reward(sim["poses"], initial_rotation, physics["reward"])
        reward["raw_metrics"].update({k: sim["diagnostics"][k] for k in
                                      ("max_energy_gain_j_per_kg", "residual_speed_m_s", "residual_spin_rad_s")})
        reward["poses"] = sim["poses"]
        reward["scene"] = meta
        return reward
    # Vessel: free-floating convex hull on a fluid surface, in SPlisHSPlasH.
    scene = scenes.build_float_scene(body["body_obj"], body["body_mesh"], scene_config(physics, branch, settings), out)
    sim = solver.run_pose_simulation(scene["scene_path"], physics["splishsplash_python_lib"],
                                     int(branch_cfg["steps"]), out / "solver", frame_every)
    _save_frames(sim["frames"], out / "frames.npz")
    meta = scene["metadata"]
    initial_rotation = scenes.axis_angle_matrix(
        meta.get("object_initial_rotation_axis", [1.0, 0.0, 0.0]),
        float(meta.get("object_initial_rotation_angle_rad", 0.0)))
    reward = rewards.pose_reward(sim["poses"], initial_rotation, physics["reward"])
    reward["poses"] = sim["poses"]
    reward["scene"] = scene["metadata"]
    return reward


def evaluate_container(body: dict[str, Any], physics: dict[str, Any], settings: dict[str, Any],
                       out: Path, frame_every: int) -> dict[str, Any]:
    branch_cfg = physics["branches"][cat.BRANCH_CONTAINER]
    scene = scenes.build_container_scene(
        body["body_obj"], body["body_mesh"],
        scene_config(physics, cat.BRANCH_CONTAINER, settings), out)
    sim = solver.run_fluid_simulation(scene["scene_path"], physics["splishsplash_python_lib"],
                                      int(branch_cfg["steps"]), out / "solver", frame_every)
    _save_frames(sim["frames"], out / "frames.npz")
    reward = rewards.container_reward(sim["final_positions"], scene["metadata"], physics["reward"])
    reward["scene"] = scene["metadata"]
    return reward


def evaluate_pipe(body: dict[str, Any], physics: dict[str, Any], settings: dict[str, Any],
                  out: Path, frame_every: int) -> dict[str, Any]:
    branch_cfg = physics["branches"][cat.BRANCH_PIPE]
    mesh = body["visual_mesh"]
    radius = float(branch_cfg["particle_radius"])
    blocked_fraction = float(branch_cfg["bore_blocked_fraction"])

    voxels = pipe.voxelize(mesh, float(branch_cfg["voxel_pitch_m"]), blocked_fraction)
    openings = pipe.resolve_openings(mesh, voxels, settings.get("reference_glb"),
                                     float(physics["mesh"]["target_longest_extent_m"]),
                                     blocked_fraction)
    planes = pipe.measurement_planes(openings, list(branch_cfg["plane_fractions"]), radius)
    # target_plane_fraction is the plane the body is cut past (1.0 = outlet, no cut);
    # the score averages the particle ratio over score_plane_fractions, all of them
    # at or before the target.  Both are curriculum knobs.  Without the list the
    # target plane alone is scored, as before.
    target_fraction = float(branch_cfg["target_plane_fraction"])
    target = pipe.plane_name(target_fraction)
    score_fractions = [float(f) for f in (branch_cfg.get("score_plane_fractions") or [target_fraction])]
    score_planes = [pipe.plane_name(f) for f in score_fractions]
    names = {p["name"] for p in planes}
    missing = [name for name in (target, *score_planes) if name not in names]
    if missing:
        raise ValueError(f"planes {missing} are not among the measurement planes {sorted(names)}")
    if max(score_fractions) > target_fraction:
        raise ValueError(f"score_plane_fractions {score_fractions} reach past target_plane_fraction {target_fraction}")
    target_plane = next(p for p in planes if p["name"] == target)

    # Stage k only asks the pipe to conduct up to plane k: cut it just past there.
    cut_plane = None if target == "outlet" else target_plane
    pipe_obj = out / "pipe_body.obj"
    simulated = pipe.body_mesh(voxels, cut_plane, cut_margin=2.0 * radius)
    if simulated is None:
        return {"score": 0.0,
                "raw_metrics": {"invalid_reason": "no_geometry_upstream_of_target_plane",
                                "target_plane": target, "opening_source": openings["source"]}}
    simulated.export(pipe_obj)

    flow = np.asarray(planes[-1]["center"], dtype=float) - np.asarray(planes[0]["center"], dtype=float)
    flow /= max(float(np.linalg.norm(flow)), 1e-12)
    scene = scenes.build_pipe_scene(
        body_obj=pipe_obj, domain_bounds=np.asarray(mesh.bounds, dtype=float), openings=openings,
        flow_direction=flow, output_dir=out,
        inflow_velocity_m_s=float(branch_cfg["inflow_velocity"]),
        fluid_density_kg_m3=float(branch_cfg["fluid_density"]),
        particle_radius_m=radius,
        time_step_size_s=float(branch_cfg["time_step_size"]),
        viscosity=float(branch_cfg["viscosity"]),
        steps=int(branch_cfg["steps"]),
        boundary_handling_method=int(branch_cfg["boundary_handling_method"]),
        volume_map_cell_m=float(branch_cfg["volume_map_cell_m"]),
        max_emitter_width_particles=int(branch_cfg["max_emitter_width_particles"]),
        gravity_along_flow=bool(branch_cfg["gravity_along_flow"]))
    bore = pipe.measurement_bore(voxels, openings)
    sim = solver.run_crossing_simulation(scene["scene_path"], physics["splishsplash_python_lib"],
                                         int(branch_cfg["steps"]), out / "solver", planes,
                                         bore, recycle_jump=8.0 * radius, frame_every=frame_every)
    _save_frames(sim["frames"], out / "frames.npz")
    reward = rewards.pipe_reward(sim["history"], planes, target,
                                 float(branch_cfg["transient_fraction"]), physics["reward"],
                                 score_planes=score_planes)
    reward["raw_metrics"]["opening_source"] = openings["source"]
    reward["raw_metrics"]["bore_voxels"] = int(voxels.bore.sum())
    write_json(out / "pipe_geometry.json", {
        "openings": openings, "planes": planes, "target_plane": target, "score_planes": score_planes,
        "scene": scene["metadata"]})
    if frame_every > 0:
        np.save(out / "bore_voxels.npy", bore.world(np.argwhere(bore.bore)).astype(np.float32))
    return reward


def evaluate_wind(body: dict[str, Any], physics: dict[str, Any], settings: dict[str, Any],
                  out: Path) -> dict[str, Any]:
    """Lattice-Boltzmann wind tunnel (phyfuncgen/physics/xlb_tunnel.py) for airplanes and vehicles.

    ``wind_axis`` is the direction the air travels, from the object's front to its
    rear.  Airplane: the freestream is inclined upward by the angle of attack and
    the lift coefficient uses a fixed reference area, the square of the normalised
    longest side.  Vehicle: head-on freestream; the drag and downforce coefficients
    use the frontal area of the bounding box.
    """
    branch_cfg = physics["branches"][cat.BRANCH_WIND]
    mesh = body["visual_mesh"]
    wind_axis = str(settings.get("wind_axis") or branch_cfg["default_wind_axis"])
    object_class = str(settings.get("object_class") or "vehicle")
    lift_axis = scenes.axis_vector(branch_cfg["lift_axis"])
    extent = float(physics["mesh"]["target_longest_extent_m"])
    if object_class == "airplane":
        incidence = np.radians(float(branch_cfg["airplane_incidence_deg"]))
        flow = np.cos(incidence) * scenes.axis_vector(wind_axis) + np.sin(incidence) * lift_axis
        area = extent ** 2
    else:
        flow = scenes.axis_vector(wind_axis)
        area = meshlib.bbox_frontal_area(np.asarray(mesh.bounds, dtype=float), flow)
    try:
        coefficients = xlb_tunnel.coefficients(mesh, flow=flow, lift=lift_axis, reference_area_m2=area,
                                               target_longest_extent_m=extent, xlb_cfg=branch_cfg["xlb"], out_dir=out)
    except xlb_tunnel.TunnelFailed as exc:
        raise RuntimeError(f"xlb tunnel failed: {exc}") from exc
    if object_class == "airplane":
        coefficients["incidence_deg"] = float(branch_cfg["airplane_incidence_deg"])
        reward = rewards.airplane_reward(coefficients, physics["reward"])
    else:
        reward = rewards.vehicle_reward(coefficients, physics["reward"])
    reward["raw_metrics"].update(object_class=object_class, wind_axis=wind_axis)
    return reward


def evaluate(glb_path: str | Path, output_dir: str | Path, branch: str, physics: dict[str, Any],
             settings: dict[str, Any], frame_every: int = 0) -> dict[str, Any]:
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    body = meshlib.prepare_body(glb_path, out, physics["mesh"],
                                str(physics["branches"][branch]["body_mesh"]))
    try:
        if branch in (cat.BRANCH_FLOAT, cat.BRANCH_STATIC):
            reward = evaluate_pose(branch, body, physics, settings, out, frame_every)
        elif branch == cat.BRANCH_CONTAINER:
            reward = evaluate_container(body, physics, settings, out, frame_every)
        elif branch == cat.BRANCH_PIPE:
            reward = evaluate_pipe(body, physics, settings, out, frame_every)
        elif branch == cat.BRANCH_WIND:
            reward = evaluate_wind(body, physics, settings, out)
        else:
            raise ValueError(f"unknown branch: {branch}")
    except scenes.NotEvaluable as exc:
        # An object-level limitation, not a property of this sample: no score.
        reward = {"score": None, "raw_metrics": {"not_evaluable": str(exc)}}
    finally:
        # The solver leaves its boundary maps here: 20-70 MB per mesh, never reused.
        shutil.rmtree(out / "Cache", ignore_errors=True)
    payload = {"glb_path": str(glb_path), "branch": branch, "settings": settings,
               "branch_config": physics["branches"][branch],
               "elapsed_seconds": time.time() - started, "reward": reward}
    write_json(out / "reward.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one generated mesh under one physics branch.")
    parser.add_argument("--glb-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--branch", required=True, choices=list(cat.ALL_BRANCHES))
    parser.add_argument("--physics-json", required=True, help="resolved cfg['physics']")
    parser.add_argument("--settings-json", default=None, help="per-candidate settings")
    parser.add_argument("--frame-every", type=int, default=0,
                        help="also save particle frames every N steps (visualisation only)")
    args = parser.parse_args()
    settings = read_json(args.settings_json) if args.settings_json else {}
    payload = evaluate(args.glb_path, args.output_dir, args.branch,
                       read_json(args.physics_json), settings, args.frame_every)
    print(json.dumps({"branch": payload["branch"], "score": payload["reward"]["score"],
                      "elapsed_seconds": round(payload["elapsed_seconds"], 1)}))


if __name__ == "__main__":
    main()
