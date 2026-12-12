"""Lattice-Boltzmann (XLB) wind tunnel for airplanes and vehicles.

``coefficients`` turns a normalised mesh into a voxel body in the tunnel frame
(flow +x, lift +y), fills it, hands it to ``xlb_runner.py`` running under the XLB
virtual environment on the GPU, and returns force coefficients on the caller's
reference area.  The body spans 64 cells along its longest side, the resolution
of the sparse structure the generator is fine-tuned on, and the tunnel runs at a
Reynolds number of 1,000 on the body length (configs/physics.yaml,
``branches.wind_drag.xlb``).
"""
from __future__ import annotations

import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).resolve().with_name("xlb_runner.py")


class TunnelFailed(RuntimeError):
    """The lattice-Boltzmann run did not produce a finite force."""


def _frame(flow: np.ndarray, lift: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal tunnel frame: unit flow, lift made normal to it, and the side axis."""
    flow = flow / np.linalg.norm(flow)
    lift = lift - flow * float(np.dot(lift, flow))
    lift = lift / np.linalg.norm(lift)
    side = np.cross(flow, lift)
    return flow, lift, side


def fill_from_outside(shell: np.ndarray) -> np.ndarray:
    """Solid = every voxel not reachable from the border through empty space, after
    closing one-voxel gaps.  Objaverse and generated meshes are rarely watertight,
    and trimesh's own fill leaves such shells hollow."""
    from scipy import ndimage
    padded = np.pad(shell, 2)
    closed = ndimage.binary_closing(padded, structure=np.ones((3, 3, 3), bool), iterations=1) | padded
    labels, _ = ndimage.label(~closed)
    border = np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(), labels[:, -1].ravel(),
                                       labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))
    exterior = np.isin(labels, border[border > 0])
    return (~exterior)[2:-2, 2:-2, 2:-2] | shell


def voxelize(mesh: trimesh.Trimesh, flow: np.ndarray, lift: np.ndarray, cells: int) -> dict[str, Any]:
    """Rotate ``mesh`` so the wind is +x and lift +y, scale its longest extent to
    ``cells`` lattice units and voxelise it at unit pitch."""
    flow, lift, side = _frame(np.asarray(flow, float), np.asarray(lift, float))
    rotation = np.stack([flow, lift, side])
    vertices = np.asarray(mesh.vertices, dtype=float) @ rotation.T
    vertices -= vertices.min(axis=0)
    extent_m = float(vertices.max(axis=0).max())
    scale = cells / max(extent_m, 1e-9)
    rotated = trimesh.Trimesh(vertices * scale, mesh.faces, process=False)
    shell = np.asarray(rotated.voxelized(pitch=1.0).matrix, dtype=bool)
    occ = fill_from_outside(shell)
    return {"occ": occ, "scale_cells_per_m": scale, "extents_cells": (vertices.max(axis=0) * scale).tolist(),
            "shell_voxels": int(shell.sum()), "filled_voxels": int(occ.sum()),
            "frontal_area_cells": float(occ.any(axis=0).sum()), "body_length_cells": int(occ.any(axis=(1, 2)).sum())}


class _Slot:
    """One of ``count`` GPU slots, held through an exclusive file lock so that no
    more than ``count`` tunnels share the GPU with the generator at once."""

    def __init__(self, directory: Path, count: int, timeout_s: float):
        self.directory, self.count, self.timeout_s, self.handle = directory, int(count), float(timeout_s), None

    def __enter__(self):
        self.index = 0
        if self.count <= 0:
            return self
        self.directory.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + self.timeout_s
        while True:
            for i in range(self.count):
                handle = open(self.directory / f"slot{i}.lock", "w")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.handle = handle
                    self.index = i
                    return self
                except OSError:
                    handle.close()
            if time.time() > deadline:
                raise TunnelFailed(f"no GPU slot free within {self.timeout_s:.0f} s")
            time.sleep(2.0)

    def __exit__(self, *exc):
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()


def run_tunnel(occ: np.ndarray, xlb_cfg: dict[str, Any], out_dir: Path, *, reference_area_cells: float,
               body_length_cells: int) -> dict[str, Any]:
    """Run the XLB tunnel on ``occ`` in a subprocess; returns the runner's result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    body_path, params_path, result_path = out_dir / "xlb_body.npz", out_dir / "xlb_params.json", out_dir / "xlb_result.json"
    np.savez_compressed(body_path, occ=occ)
    params = {"grid": [int(v) for v in xlb_cfg["grid"]], "body_centre_x": int(xlb_cfg["body_centre_x"]),
              "lattice_speed": float(xlb_cfg["lattice_speed"]), "reynolds": float(xlb_cfg["reynolds"]),
              "body_length_cells": int(body_length_cells), "reference_area_cells": float(reference_area_cells),
              "collision": str(xlb_cfg["collision"]), "steps": int(xlb_cfg["steps"]),
              "sample_every": int(xlb_cfg["sample_every"]), "average_fraction": float(xlb_cfg["average_fraction"]),
              "init_uniform": bool(xlb_cfg.get("init_uniform", False))}
    json.dump(params, open(params_path, "w"))
    cache_dir = Path(str(xlb_cfg["cache_dir"]))
    cache_dir = cache_dir if cache_dir.is_absolute() else REPO_ROOT / cache_dir
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}   # the runner must not see this package
    env["WARP_CACHE_PATH"] = str(cache_dir / "warp")
    env.setdefault("OMP_NUM_THREADS", "4")
    # Which GPUs the tunnels use and how many run at once.  Defaults: the caller's GPUs and
    # xlb.max_concurrent.  XLB_CUDA_VISIBLE_DEVICES ("1,2,3") spreads them over other GPUs
    # (slot i uses device i mod n).
    devices = [d.strip() for d in os.environ.get("XLB_CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    count = int(xlb_cfg.get("max_concurrent", 0))
    command = [str(xlb_cfg["python"]), str(RUNNER), "--body", str(body_path), "--params", str(params_path), "--out", str(result_path)]
    slots = cache_dir / "slots" / socket.gethostname()   # one GPU budget per node
    with open(out_dir / "xlb_runner.log", "w", encoding="utf-8") as log, \
            _Slot(slots, count, float(xlb_cfg.get("timeout_s", 1800))) as slot:
        if devices:
            env["CUDA_VISIBLE_DEVICES"] = devices[int(getattr(slot, "index", 0) or 0) % len(devices)]
        completed = subprocess.run(command, cwd=str(out_dir), stdout=log, stderr=subprocess.STDOUT, env=env,
                                   timeout=float(xlb_cfg.get("timeout_s", 1800)), check=False)
    body_path.unlink(missing_ok=True)
    if completed.returncode != 0 or not result_path.exists():
        raise TunnelFailed(f"xlb_runner exited with {completed.returncode}; see {out_dir / 'xlb_runner.log'}")
    result = json.load(open(result_path))
    if not result.get("finite"):
        raise TunnelFailed("xlb_runner produced a non-finite force")
    return result


def coefficients(mesh: trimesh.Trimesh, *, flow: np.ndarray, lift: np.ndarray, reference_area_m2: float,
                 target_longest_extent_m: float, xlb_cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Lift, drag and side-force coefficients of ``mesh`` in the XLB tunnel, on
    ``reference_area_m2`` (the mesh is normalised to ``target_longest_extent_m``)."""
    cells = int(xlb_cfg["body_cells"])
    vox = voxelize(mesh, flow, lift, cells)
    scale = cells / float(target_longest_extent_m)   # lattice units per metre
    area_cells = float(reference_area_m2) * scale * scale
    result = run_tunnel(vox["occ"], xlb_cfg, out_dir, reference_area_cells=area_cells,
                        body_length_cells=max(vox["body_length_cells"], 1))
    return {
        "lift_coefficient": float(result["lift_coefficient"]),
        "drag_coefficient": float(result["drag_coefficient"]),
        "side_force_coefficient": float(result["side_force_coefficient"]),
        "reference_area_m2": float(reference_area_m2),
        "xlb_drag_quarters": result["drag_quarters"], "xlb_lift_quarters": result["lift_quarters"],
        "xlb_drag_std": result["drag_std"], "xlb_lift_std": result["lift_std"],
        "xlb_body_voxels": result["body_voxels"], "xlb_shell_voxels": vox["shell_voxels"],
        "xlb_frontal_area_cells": vox["frontal_area_cells"], "xlb_body_length_cells": vox["body_length_cells"],
        "xlb_rho_max": result["rho_max"], "xlb_max_speed": result["max_speed"],
        "xlb_steps": result["steps_done"], "xlb_wall_seconds": result["wall_seconds"],
    }
