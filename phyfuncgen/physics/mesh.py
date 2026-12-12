"""Mesh loading, normalisation and the convex-hull proxy.

Every branch normalises the generated mesh first: it is centred and its longest
bounding-box extent is scaled to a fixed length, so a geometry cannot change its
reward by changing its size.

Which body the solver sees depends on the branch.  The floating and static
branches use the convex hull (a hull has no cavity to flood and a clean contact
surface).  The container, pipe and wind branches use the normalised mesh itself:
a hull would seal the very cavity or bore those branches measure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def load_as_mesh(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"unsupported mesh type for {path}: {type(loaded)!r}")
    if mesh.vertices.size == 0 or mesh.faces.size == 0:
        raise ValueError(f"mesh has no vertices or faces: {path}")
    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    return mesh


def normalize_mesh(mesh: trimesh.Trimesh, target_longest_extent: float) -> trimesh.Trimesh:
    bounds = np.asarray(mesh.bounds, dtype=float)
    longest = float((bounds[1] - bounds[0]).max())
    if longest <= 0:
        raise ValueError("cannot normalise a zero-size mesh")
    normalized = mesh.copy()
    normalized.apply_translation(-bounds.mean(axis=0))
    normalized.apply_scale(float(target_longest_extent) / longest)
    return normalized


def load_normalized(path: str | Path, target_longest_extent: float) -> trimesh.Trimesh:
    return normalize_mesh(load_as_mesh(path), target_longest_extent)


def convex_hull_proxy(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Convex hull of the whole mesh."""
    proxy = mesh.convex_hull.copy()
    proxy.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(proxy)
    return proxy


def prepare_body(glb_path: str | Path, output_dir: str | Path, mesh_cfg: dict[str, Any],
                 body_mesh: str) -> dict[str, Any]:
    """Normalise a generated mesh and export the body the solver will load."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    visual = load_normalized(glb_path, float(mesh_cfg["target_longest_extent_m"]))
    if body_mesh == "convex_hull":
        body = convex_hull_proxy(visual)
    elif body_mesh == "visual":
        body = visual
    else:
        raise ValueError(f"unsupported body_mesh={body_mesh!r}; expected convex_hull or visual")
    body_obj = output_dir / "body.obj"
    body.export(body_obj)
    return {"visual_mesh": visual, "body_mesh": body, "body_obj": body_obj}


def bbox_frontal_area(bounds: np.ndarray, wind_dir: np.ndarray) -> float:
    """Area of the bounding box projected onto the plane normal to the wind."""
    wind_dir = wind_dir / max(float(np.linalg.norm(wind_dir)), 1e-8)
    helper = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(helper, wind_dir))) > 0.9:
        helper = np.array([0.0, 0.0, 1.0])
    u = np.cross(wind_dir, helper)
    u /= max(float(np.linalg.norm(u)), 1e-8)
    v = np.cross(wind_dir, u)
    v /= max(float(np.linalg.norm(v)), 1e-8)
    corners = np.asarray(trimesh.bounds.corners(bounds), dtype=float)
    span_u = float((corners @ u).max() - (corners @ u).min())
    span_v = float((corners @ v).max() - (corners @ v).min())
    return max(span_u, 1e-8) * max(span_v, 1e-8)
