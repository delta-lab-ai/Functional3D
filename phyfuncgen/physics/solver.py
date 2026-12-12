"""SPlisHSPlasH driver loops.

One loop per kind of measurement:

============  ==============  ============================================
loop          body            what is recorded
============  ==============  ============================================
pose          free to move    body pose (vessel, everyday object)
fluid         fixed           fluid particle positions (container)
crossing      fixed           plane crossings (pipe)
============  ==============  ============================================

All loops execute an exact number of solver steps from Python.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


def import_splishsplash(python_lib: str | Path):
    """Import ``pysplishsplash`` from its local build directory."""
    lib = str(Path(python_lib).expanduser().resolve())
    if lib not in sys.path:
        sys.path.insert(0, lib)
    import pysplishsplash as sph

    os.environ.setdefault("SPLISHSPLASH_ROOT", str(Path(lib).parents[1]))
    return sph


def splishsplash_root(python_lib: str | Path) -> Path:
    return Path(python_lib).expanduser().resolve().parents[1]


def _open(scene_path: str | Path, python_lib: str | Path, output_dir: str | Path):
    sph = import_splishsplash(python_lib)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = sph.Exec.SimulatorBase()
    base.init(
        useGui=False,
        programName=str(splishsplash_root(python_lib) / "bin/SPHSimulator"),
        sceneFile=str(Path(scene_path).resolve()),
        outputDir=str(output_dir.resolve()),
        stopAt=-1.0,
        initialPause=False,
    )
    return sph, base


def _run(base, steps: int, callback: Callable[[], None]) -> None:
    base.setTimeStepCB(callback)
    base.initSimulation()
    base.deferredInit()
    try:
        for _ in range(int(steps)):
            if not base.timeStepNoGUI():
                break
    finally:
        base.cleanup()


def _fluid_positions(sph) -> np.ndarray:
    """Positions of the active fluid particles as an ``(N, 3)`` float array."""
    sim = sph.Simulation.getCurrent()
    if sim.numberOfFluidModels() == 0:
        return np.empty((0, 3), dtype=np.float32)
    model = sim.getFluidModel(0)
    count = int(model.numActiveParticles())
    if count == 0:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(model.getFieldBuffer("position"))[:count].copy()


def _fluid_ids_and_positions(sph) -> tuple[np.ndarray, np.ndarray, int]:
    """Persistent ids and positions of the active particles, and the id capacity.

    The solver re-sorts its particle arrays every few hundred steps for cache
    locality, so an array index does not identify a particle from one step to
    the next.  The ``id`` field is sorted along with the particles and does.
    """
    sim = sph.Simulation.getCurrent()
    if sim.numberOfFluidModels() == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3)), 0
    model = sim.getFluidModel(0)
    count = int(model.numActiveParticles())
    if count == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3)), int(model.numParticles())
    ids = np.asarray(model.getFieldBuffer("id"))[:count].astype(np.int64)
    positions = np.asarray(model.getFieldBuffer("position"))[:count].astype(float)
    return ids, positions, int(model.numParticles())


def _dynamic_boundary(sph):
    sim = sph.Simulation.getCurrent()
    for index in range(sim.numberOfBoundaryModels()):
        boundary = sim.getBoundaryModel(index)
        if boundary.getRigidBodyObject().isDynamic():
            return boundary
    return None


def _vector(value: Any) -> list[float]:
    return np.asarray(value, dtype=float).reshape(-1).tolist()


# ---------------------------------------------------------------------------
# pose: float branch
# ---------------------------------------------------------------------------

def run_pose_simulation(scene_path: str | Path, python_lib: str | Path, steps: int,
                        output_dir: str | Path, frame_every: int = 0) -> dict[str, Any]:
    """Record the free body's pose after the first step, the last, and optionally between."""
    sph, base = _open(scene_path, python_lib, output_dir)
    state: dict[str, Any] = {"body": None, "step": 0}
    poses: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []

    def callback() -> None:
        state["step"] += 1
        step = state["step"]
        first = state["body"] is None
        if first:
            boundary = _dynamic_boundary(sph)
            if boundary is None:
                return
            state["body"] = boundary.getRigidBodyObject()
        periodic = frame_every > 0 and step % frame_every == 0
        if not (first or step >= int(steps) or periodic):
            return
        body = state["body"]
        poses.append({"step": step,
                      "position": _vector(body.getPosition()),
                      "quaternion_xyzw": _vector(body.getRotation())})
        if frame_every > 0:
            frames.append({"step": step, "positions": _fluid_positions(sph)})

    _run(base, steps, callback)
    if not poses:
        raise RuntimeError("no dynamic rigid body was found in the scene")
    return {"executed_steps": state["step"], "poses": poses, "frames": frames}


# ---------------------------------------------------------------------------
# fluid: container branch
# ---------------------------------------------------------------------------

def run_fluid_simulation(scene_path: str | Path, python_lib: str | Path, steps: int,
                         output_dir: str | Path, frame_every: int = 0) -> dict[str, Any]:
    """Record fluid positions at the last step, and optionally between."""
    sph, base = _open(scene_path, python_lib, output_dir)
    state = {"step": 0}
    frames: list[dict[str, Any]] = []

    def callback() -> None:
        state["step"] += 1
        step = state["step"]
        periodic = frame_every > 0 and (step == 1 or step % frame_every == 0)
        if step >= int(steps) or periodic:
            frames.append({"step": step, "positions": _fluid_positions(sph)})

    _run(base, steps, callback)
    final = frames[-1]["positions"] if frames else np.empty((0, 3), dtype=np.float32)
    return {"executed_steps": state["step"], "final_positions": final, "frames": frames}


# ---------------------------------------------------------------------------
# crossing: pipe branch
# ---------------------------------------------------------------------------

def run_crossing_simulation(scene_path: str | Path, python_lib: str | Path, steps: int,
                            output_dir: str | Path, planes: list[dict[str, Any]],
                            bore, recycle_jump: float, frame_every: int = 0) -> dict[str, Any]:
    """Count, per step, the particles that cross each measurement plane for the first time.

    A particle crosses a plane when its signed distance along the plane normal
    goes from negative to non-negative between two consecutive steps.

    * The first plane is the inlet.  A crossing within its ``radius`` means the
      particle has entered the pipe.
    * Every later plane only counts particles that entered through the inlet
      and are inside ``bore`` (a ``pipe.VoxelPipe``) when they cross, so water
      running down the outside of the pipe, or reaching the bore some other
      way, is never counted.  A plane with a ``radius`` also requires the
      crossing to be within that radius of its centre.

    Each particle is counted at most once per plane, so fluid sloshing back and
    forth across a plane is not counted again and again.  A particle that moves
    more than ``recycle_jump`` in one step has been recycled by the emitter and
    starts over as a new particle.
    """
    sph, base = _open(scene_path, python_lib, output_dir)
    centers = [np.asarray(p["center"], dtype=float) for p in planes]
    normals = [np.asarray(p["normal"], dtype=float) for p in planes]
    state: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []

    def callback() -> None:
        step = len(history) + 1
        ids, after, capacity = _fluid_ids_and_positions(sph)
        if not state:
            state["previous"] = np.zeros((capacity, 3))
            state["last_seen"] = np.zeros(capacity, dtype=np.int64)
            state["counted"] = np.zeros((len(planes), capacity), dtype=bool)
        previous, last_seen, counted = state["previous"], state["last_seen"], state["counted"]

        before = previous[ids]
        tracked = last_seen[ids] == step - 1
        recycled = tracked & (np.linalg.norm(after - before, axis=1) > recycle_jump)
        counted[:, ids[recycled | ~tracked]] = False
        tracked &= ~recycled

        counts = {p["name"]: 0 for p in planes}
        for index, (plane, center, normal) in enumerate(zip(planes, centers, normals)):
            crossed = np.flatnonzero(tracked & ~counted[index, ids]
                                     & ((before - center) @ normal < 0.0)
                                     & ((after - center) @ normal >= 0.0))
            if len(crossed) == 0:
                continue
            if index > 0:
                crossed = crossed[counted[0, ids[crossed]]]
                crossed = crossed[bore.in_bore(after[crossed])]
            if plane["radius"] is not None:
                offset = after[crossed] - center
                radial = offset - np.outer(offset @ normal, normal)
                crossed = crossed[np.linalg.norm(radial, axis=1) <= plane["radius"]]
            counted[index, ids[crossed]] = True
            counts[plane["name"]] = int(len(crossed))

        previous[ids] = after
        last_seen[ids] = step
        history.append({"active_particles": int(len(ids)), "crossings": counts})
        if frame_every > 0 and (step == 1 or step % frame_every == 0 or step >= int(steps)):
            frames.append({"step": step, "positions": after.astype(np.float32)})

    _run(base, steps, callback)
    return {"executed_steps": len(history), "history": history, "frames": frames}
