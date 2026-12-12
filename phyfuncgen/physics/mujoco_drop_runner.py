"""Rigid-body drop test in MuJoCo, run as a subprocess by ``phyfuncgen.physics.rigid``.

    <python with mujoco> mujoco_drop_runner.py spec.json result.json

Stand-alone on purpose: it runs under an interpreter that has ``mujoco`` and ``trimesh`` (the training
environment need not) and imports nothing from the package.  The spec holds the body mesh (the convex hull the evaluation
exported, normalised, +Y up), the release (tilt axis and angle in the +Y-up frame, height of the lowest
point above the ground), density, friction, time step, number of steps and the frame interval.

The body is one free rigid body on an infinite ground plane.  MuJoCo is z-up, so the mesh frame (x, y, z)
is mapped to (x, -z, y), a proper rotation; poses are written back in the +Y-up frame as the position of
the mesh-frame origin and the orientation quaternion (x, y, z, w), which at release equals the tilt.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])        # MuJoCo (z-up) coordinates -> +Y-up coordinates


def matrix_to_quat_xyzw(R: np.ndarray) -> list[float]:
    t = float(np.trace(R))
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return [float(x), float(y), float(z), float(w)]


def run(spec: dict) -> dict:
    import mujoco
    import trimesh

    hull = trimesh.load(spec["body_obj"], force="mesh", process=False)
    vertices = np.asarray(hull.vertices, dtype=float) @ C          # row vectors: (x, y, z) -> (x, -z, y)
    faces = np.asarray(hull.faces, dtype=int)
    axis = np.asarray(spec["tilt_axis"], dtype=float) @ C
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 0.0 else np.array([1.0, 0.0, 0.0])
    angle = math.radians(float(spec["tilt_angle_deg"]))
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    R0 = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    z0 = float(spec["release_height_m"]) - float((vertices @ R0.T)[:, 2].min())
    quat = [math.cos(angle / 2.0), *(math.sin(angle / 2.0) * axis)]
    friction, dt = float(spec["friction"]), float(spec["time_step"])
    xml = f"""<mujoco>
  <option timestep="{dt}" gravity="0 0 -9.81"/>
  <asset><mesh name="hull" vertex="{' '.join(f'{x:.6f}' for x in vertices.ravel())}" face="{' '.join(str(int(i)) for i in faces.ravel())}"/></asset>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 1" friction="{friction} 0.005 0.0001"/>
    <body name="object" pos="0 0 {z0:.6f}" quat="{' '.join(f'{q:.8f}' for q in quat)}">
      <freejoint/>
      <geom name="hull" type="mesh" mesh="hull" density="{float(spec['density'])}" friction="{friction} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    steps, frame_every = int(spec["steps"]), int(spec.get("frame_every") or 0)
    energy0 = 9.81 * float(data.subtree_com[1][2])
    max_gain, poses, velocity = 0.0, [], np.zeros(6)
    for step in range(1, steps + 1):
        mujoco.mj_step(model, data)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, 1, velocity, 0)
        max_gain = max(max_gain, 9.81 * float(data.subtree_com[1][2]) + 0.5 * float(velocity[3:] @ velocity[3:]) - energy0)
        if step == 1 or step == steps or (frame_every > 0 and step % frame_every == 0):
            R = C @ data.xmat[1].reshape(3, 3) @ C.T
            poses.append({"step": step, "position": [float(v) for v in C @ data.xpos[1]], "quaternion_xyzw": matrix_to_quat_xyzw(R)})
    return {"poses": poses, "object_initial_translation": [0.0, z0, 0.0],
            "diagnostics": {"max_energy_gain_j_per_kg": max_gain, "residual_speed_m_s": float(np.linalg.norm(velocity[3:])),
                            "residual_spin_rad_s": float(np.linalg.norm(velocity[:3])), "mass_kg": float(model.body_mass[1]),
                            "hull_vertices": int(len(vertices)), "mujoco_version": mujoco.__version__}}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        result = run(json.load(handle))
    with open(sys.argv[2], "w", encoding="utf-8") as handle:
        json.dump(result, handle)
