"""Pipe measurement geometry, worked out on a voxel grid.

The pipe reward is a particle ratio: how many particles cross a target plane for
every particle that enters at the inlet.  Getting there needs four things from
the mesh, and all four are read off one voxelisation:

``solid``
    Everything fluid cannot occupy: the surface plus whatever it encloses.  It is
    found by flooding the free space from the grid boundary, so a closed shell
    comes out filled and sub-voxel seams in the mesh are sealed.  The simulated
    body is the surface of this solid, not the input mesh.

``bore``
    Free space that is enclosed: reachable from outside, yet with most of the 26
    ray directions blocked by solid.  This is the inside of the pipe, including
    elbows and branches.

openings
    Where a bore meets the open exterior.  A connected bore with at least two
    such mouths is a through passage; its two farthest mouths are the inlet and
    the outlet.

planes
    The inlet, three intermediate planes at 1/4, 2/4 and 3/4 of the inlet-outlet
    span, and the outlet.  An intermediate plane is unbounded, so a crossing only
    counts for a particle inside the bore.

A curriculum stage asks for a conducting bore only up to its target plane.  To
make that literal the solid is cut just past the target plane before simulating:
whatever lies beyond the cut -- an internal wall, a capped end -- cannot stop the
flow, so a pipe scores well at stage k as soon as its first k quarters conduct.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

from phyfuncgen.physics import mesh as meshlib

RAY_DIRECTIONS = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
FULL_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
GRID_PADDING = 3


@dataclass
class VoxelPipe:
    origin: np.ndarray      # world position of the grid corner
    pitch: float
    solid: np.ndarray       # bool grid
    bore: np.ndarray        # bool grid, a subset of the free space

    def world(self, index: np.ndarray) -> np.ndarray:
        """World position of voxel centres."""
        return self.origin + (np.asarray(index, dtype=float) + 0.5) * self.pitch

    def in_bore(self, points: np.ndarray) -> np.ndarray:
        index = np.floor((np.asarray(points, dtype=float) - self.origin) / self.pitch).astype(int)
        valid = np.all((index >= 0) & (index < np.asarray(self.bore.shape)), axis=1)
        inside = np.zeros(len(index), dtype=bool)
        inside[valid] = self.bore[index[valid, 0], index[valid, 1], index[valid, 2]]
        return inside


# ---------------------------------------------------------------------------
# Voxelisation
# ---------------------------------------------------------------------------

def _shift(grid: np.ndarray, direction: tuple[int, int, int]) -> np.ndarray:
    """``out[v] = grid[v + direction]``, false outside the grid."""
    out = np.zeros_like(grid)
    source = tuple(slice(max(d, 0), n + min(d, 0)) for d, n in zip(direction, grid.shape))
    target = tuple(slice(max(-d, 0), n + min(-d, 0)) for d, n in zip(direction, grid.shape))
    out[target] = grid[source]
    return out


def _blocked_ray_count(solid: np.ndarray) -> np.ndarray:
    """For every voxel, how many of the 26 ray directions hit a solid voxel."""
    count = np.zeros(solid.shape, dtype=np.uint8)
    for direction in RAY_DIRECTIONS:
        blocked = np.zeros_like(solid)
        for _ in range(max(solid.shape)):
            grown = blocked | _shift(solid | blocked, direction)
            if np.array_equal(grown, blocked):
                break
            blocked = grown
        count += blocked
    return count


def voxelize(mesh: trimesh.Trimesh, pitch: float, blocked_fraction: float) -> VoxelPipe:
    bounds = np.asarray(mesh.bounds, dtype=float)
    origin = bounds[0] - GRID_PADDING * pitch
    shape = np.ceil((bounds[1] - bounds[0]) / pitch).astype(int) + 2 * GRID_PADDING

    surface = np.zeros(shape, dtype=bool)
    samples = int(np.clip(30.0 * float(mesh.area) / (pitch * pitch), 2e5, 3e6))
    points, _ = trimesh.sample.sample_surface(mesh, samples, seed=0)
    index = np.clip(np.floor((np.asarray(points) - origin) / pitch).astype(int), 0, shape - 1)
    surface[index[:, 0], index[:, 1], index[:, 2]] = True

    # Free space connected to the grid boundary is outside; everything else is solid.
    labels, _ = ndimage.label(~surface)
    border = np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
                             labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel()])
    exterior = np.isin(labels, np.unique(border[border > 0]))
    solid = ~exterior

    threshold = int(np.ceil(float(blocked_fraction) * len(RAY_DIRECTIONS)))
    bore = exterior & (_blocked_ray_count(solid) >= threshold)
    return VoxelPipe(origin=origin, pitch=float(pitch), solid=solid, bore=bore)


# ---------------------------------------------------------------------------
# Openings
# ---------------------------------------------------------------------------

def _mouths(voxels: VoxelPipe, component: np.ndarray, min_voxels: int) -> list[dict[str, Any]]:
    """Patches where one bore component meets the open exterior.

    Patches much smaller than the component's largest are cracks, not openings,
    and are dropped.
    """
    free = ~voxels.solid
    interface = ndimage.binary_dilation(component, structure=FULL_CONNECTIVITY) & free & ~voxels.bore
    labels, count = ndimage.label(interface, structure=FULL_CONNECTIVITY)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    if count == 0:
        return []
    min_voxels = max(min_voxels, int(0.2 * sizes.max()))
    bore_index = np.argwhere(component)
    solid_index = np.argwhere(voxels.solid)
    mouths = []
    for label in range(1, count + 1):
        patch = np.argwhere(labels == label)
        if len(patch) < min_voxels:
            continue
        centre = patch.mean(axis=0)
        patch_radius = float(np.sqrt(len(patch) / np.pi))                # in voxels
        nearby = bore_index[np.linalg.norm(bore_index - centre, axis=1) <= 3.0 * patch_radius + 2.0]
        outward = centre - nearby.mean(axis=0)
        norm = float(np.linalg.norm(outward))
        if norm < 1e-6:
            continue
        outward /= norm
        # The patch overestimates a flared mouth.  Size the opening by the bore's
        # cross-section one patch-radius further in: a one-voxel slab of bore.
        depth = (bore_index - centre) @ -outward
        off_axis = np.linalg.norm(bore_index - centre + np.outer(depth, outward), axis=1)
        lumen = bore_index[(np.abs(depth - patch_radius) <= 0.5) & (off_axis <= 2.0 * patch_radius)]
        if len(lumen) >= 3:
            radius, axis_point = float(np.sqrt(len(lumen) / np.pi)), lumen.mean(axis=0)
        else:
            radius, axis_point = patch_radius, centre - outward * patch_radius
        # The rim is where the wall around the bore ends: the outermost solid
        # voxel in a ring around the bore axis, looking outward from the slab.
        along = (solid_index - axis_point) @ outward
        around = np.linalg.norm(solid_index - axis_point - np.outer(along, outward), axis=1)
        ring = (around >= 0.6 * radius) & (around <= 1.5 * radius + 2.0)
        wall = along[ring & (along >= 0.0) & (along <= 2.0 * patch_radius + 4.0)]
        rim = float(wall.max()) if len(wall) else 0.0
        mouths.append({
            "center": voxels.world(axis_point + outward * rim),
            "outward": outward,
            "equivalent_radius": radius * voxels.pitch,
            "area": float(np.pi * radius * radius) * voxels.pitch ** 2,
        })
    return mouths


def find_passage(voxels: VoxelPipe, min_mouth_voxels: int = 12) -> dict[str, Any] | None:
    """Inlet and outlet of the longest through passage, or None if there is none."""
    labels, count = ndimage.label(voxels.bore, structure=FULL_CONNECTIVITY)
    best = None
    for label in range(1, count + 1):
        mouths = _mouths(voxels, labels == label, min_mouth_voxels)
        for first, second in itertools.combinations(mouths, 2):
            separation = float(np.linalg.norm(second["center"] - first["center"]))
            if best is None or separation > best[0]:
                best = (separation, first, second)
    if best is None:
        return None
    _, first, second = best
    # Canonical orientation: flow runs toward the larger coordinate of the span's
    # dominant axis, so every sample of an object is measured the same way round.
    span = second["center"] - first["center"]
    if span[int(np.argmax(np.abs(span)))] < 0:
        first, second = second, first
    return {"method": "voxel_through_passage", "inlet": _opening(first, inward=True),
            "outlet": _opening(second, inward=False)}


def find_blind_bore(voxels: VoxelPipe, mesh: trimesh.Trimesh,
                    min_mouth_voxels: int = 12) -> dict[str, Any] | None:
    """Openings for a bore that is open at one end only, or None if there is no bore.

    The inlet is the largest mouth of the largest bore.  The outlet is where the
    bore would come out if it kept going straight: the far side of the object
    along the inlet direction.  Fluid cannot reach it, but the span between the
    two is what the intermediate planes divide, so a blind bore earns the early
    curriculum stages in proportion to its depth.
    """
    labels, count = ndimage.label(voxels.bore, structure=FULL_CONNECTIVITY)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    for label in np.argsort(sizes)[::-1] + 1:
        mouths = _mouths(voxels, labels == label, min_mouth_voxels)
        if not mouths:
            continue
        mouth = max(mouths, key=lambda m: m["area"])
        inlet = _opening(mouth, inward=True)
        direction = np.asarray(inlet["normal"], dtype=float)
        reach = float(((np.asarray(mesh.vertices, dtype=float) - mouth["center"]) @ direction).max())
        outlet = {"center": (np.asarray(mouth["center"]) + direction * reach).tolist(),
                  "normal": direction.tolist(),
                  "equivalent_radius": inlet["equivalent_radius"], "area": inlet["area"]}
        return {"method": "voxel_blind_bore", "inlet": inlet, "outlet": outlet}
    return None


def _opening(mouth: dict[str, Any], inward: bool) -> dict[str, Any]:
    """Opening record; ``normal`` points along the flow (into the inlet, out of the outlet)."""
    normal = -mouth["outward"] if inward else mouth["outward"]
    return {"center": np.asarray(mouth["center"]).tolist(), "normal": np.asarray(normal).tolist(),
            "equivalent_radius": float(mouth["equivalent_radius"]), "area": float(mouth["area"])}


def principal_axis_openings(mesh: trimesh.Trimesh, radius_ratio: float = 0.10) -> dict[str, Any]:
    """Synthetic inlet and outlet at the two ends of the longest principal axis.

    Last resort for an object with no through passage anywhere.  The aperture is
    a narrow central channel.
    """
    vertices = np.asarray(mesh.vertices, dtype=float)
    centre = vertices.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((vertices - centre).T))
    axis = vectors[:, -1] / max(float(np.linalg.norm(vectors[:, -1])), 1e-12)
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis
    projection = (vertices - centre) @ axis
    low, high = float(np.percentile(projection, 2)), float(np.percentile(projection, 98))
    radial = vertices - centre - np.outer(projection, axis)
    radius = max(radius_ratio * float(np.linalg.norm(radial, axis=1).max()), 1e-6)

    def end(position: float) -> dict[str, Any]:
        return {"center": (centre + axis * position).tolist(), "normal": axis.tolist(),
                "equivalent_radius": float(radius), "area": float(np.pi * radius * radius)}

    return {"method": "principal_axis", "inlet": end(low), "outlet": end(high)}


def resolve_openings(mesh: trimesh.Trimesh, voxels: VoxelPipe, reference_glb: str | Path | None,
                     target_longest_extent: float, blocked_fraction: float) -> dict[str, Any]:
    """Openings for a candidate.  The first of these that applies:

    1. ``candidate``: the candidate's own through passage.
    2. ``candidate_blind``: its largest bore that is open at one end only.
    3. ``reference``: the through passage of the reference mesh of the same
       object (the pretrained model's generation), normalised the same way, so a
       candidate with no bore is still tested where the pipe ought to be open.
    4. ``principal_axis``: the two ends of the candidate's principal axis.
    """
    openings = find_passage(voxels)
    if openings is not None:
        return {**openings, "source": "candidate"}
    openings = find_blind_bore(voxels, mesh)
    if openings is not None:
        return {**openings, "source": "candidate_blind"}
    if reference_glb and Path(reference_glb).exists():
        reference = meshlib.load_normalized(reference_glb, target_longest_extent)
        openings = find_passage(voxelize(reference, voxels.pitch, blocked_fraction))
        if openings is not None:
            return {**openings, "source": "reference"}
    return {**principal_axis_openings(mesh), "source": "principal_axis"}


# ---------------------------------------------------------------------------
# Planes and the simulated body
# ---------------------------------------------------------------------------

def plane_name(fraction: float) -> str:
    return "outlet" if float(fraction) >= 1.0 else f"plane_{float(fraction):.2f}"


def measurement_planes(openings: dict[str, Any], fractions: list[float],
                       particle_radius: float) -> list[dict[str, Any]]:
    """Inlet, intermediate and outlet planes, in flow order.

    The inlet and outlet planes sit a little inside their openings and face along
    the opening's own direction; intermediate planes divide the span between
    those two and face along it.  The inlet and outlet planes are limited to
    their opening's radius (``radius`` is None for intermediate planes); see
    ``solver.run_crossing_simulation`` for what counts as a crossing.
    """
    inlet, outlet = openings["inlet"], openings["outlet"]
    inlet_normal = np.asarray(inlet["normal"], dtype=float)
    outlet_normal = np.asarray(outlet["normal"], dtype=float)
    length = float(np.linalg.norm(np.asarray(outlet["center"]) - np.asarray(inlet["center"])))
    inset = max(2.0 * particle_radius, 0.04 * length)
    start = np.asarray(inlet["center"], dtype=float) + inlet_normal * inset
    end = np.asarray(outlet["center"], dtype=float) - outlet_normal * inset
    span = end - start
    direction = span / max(float(np.linalg.norm(span)), 1e-12)

    def bounded(name: str, fraction: float, centre: np.ndarray, normal: np.ndarray,
                opening: dict[str, Any]) -> dict[str, Any]:
        return {"name": name, "fraction": fraction, "center": centre.tolist(),
                "normal": normal.tolist(),
                "radius": max(1.15 * float(opening["equivalent_radius"]), 2.5 * particle_radius)}

    planes = [bounded("inlet", 0.0, start, inlet_normal, inlet)]
    for fraction in fractions:
        planes.append({"name": plane_name(fraction), "fraction": float(fraction),
                       "center": (start + float(fraction) * span).tolist(),
                       "normal": direction.tolist(), "radius": None})
    planes.append(bounded("outlet", 1.0, end, outlet_normal, outlet))
    return planes


def body_mesh(voxels: VoxelPipe, cut_plane: dict[str, Any] | None = None,
              cut_margin: float = 0.0) -> trimesh.Trimesh | None:
    """Watertight surface of the solid, optionally cut just past ``cut_plane``.

    Returns None when nothing of the object lies upstream of the cut.
    """
    solid = voxels.solid
    if cut_plane is not None:
        centres = voxels.world(np.indices(solid.shape).reshape(3, -1).T)
        normal = np.asarray(cut_plane["normal"], dtype=float)
        signed = (centres - np.asarray(cut_plane["center"], dtype=float)) @ normal
        solid = solid & (signed <= float(cut_margin)).reshape(solid.shape)
        if not solid.any():
            return None
    volume = np.pad(solid.astype(np.float32), 1)
    vertices, faces, _, _ = measure.marching_cubes(volume, level=0.5)
    vertices = voxels.origin + (vertices - 1.0 + 0.5) * voxels.pitch
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def measurement_bore(voxels: VoxelPipe, openings: dict[str, Any]) -> VoxelPipe:
    """The bore grown out to its rims.

    Enclosure fades within about one radius of a mouth, so the detected bore
    stops short of the rim.  Growing it through free space only (never through
    the wall) by the larger opening radius, plus however far the detected bore
    still is from an opening, covers that stretch.
    """
    reach = max(float(openings["inlet"]["equivalent_radius"]),
                float(openings["outlet"]["equivalent_radius"]))
    bore_points = voxels.world(np.argwhere(voxels.bore))
    gap = 0.0
    if len(bore_points):
        for opening in (openings["inlet"], openings["outlet"]):
            distance = np.linalg.norm(bore_points - np.asarray(opening["center"], dtype=float), axis=1)
            gap = max(gap, min(float(distance.min()), reach))
    iterations = int(np.ceil((reach + gap) / voxels.pitch)) + 1
    grown = ndimage.binary_dilation(voxels.bore, iterations=iterations, mask=~voxels.solid)
    return VoxelPipe(origin=voxels.origin, pitch=voxels.pitch, solid=voxels.solid, bore=grown)
