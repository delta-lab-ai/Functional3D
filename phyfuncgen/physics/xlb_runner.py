#!/usr/bin/env python
"""Standalone XLB (lattice Boltzmann) wind tunnel for one voxel body.

Runs under the XLB virtual environment (configs/physics.yaml,
``branches.wind_drag.xlb.python``), not under the training environment: XLB 0.2.1
needs warp-lang 1.7.2 and must not import this package.
``phyfuncgen.physics.xlb_tunnel`` prepares the body and calls this script.

    python xlb_runner.py --body body.npz --params params.json --out result.json

body.npz holds ``occ``, a boolean (nx, ny, nz) occupancy in the tunnel frame (flow
along +x, lift along +y).  params.json: grid, body_centre_x, lattice_speed,
reynolds, body_length_cells, reference_area_cells, collision (BGK or KBC), steps,
sample_every, average_fraction, init_uniform.

Tunnel: equilibrium boundaries (density 1, freestream velocity) at the inlet and
the outlet, periodic across y and z, halfway bounce-back on the body,
momentum-exchange force.  Run one body per process: XLB 0.2.1 re-uses a cached
stepper kernel across boundary sets and gave a zero force for a second body in
the same process.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    params = json.load(open(args.params))
    occ = np.load(args.body)["occ"].astype(bool)

    import warp as wp
    import xlb
    from xlb.compute_backend import ComputeBackend
    from xlb.default_config import DefaultConfig
    from xlb.grid import grid_factory
    from xlb.helper.initializers import initialize_eq
    from xlb.operator.boundary_condition import EquilibriumBC, HalfwayBounceBackBC
    from xlb.operator.force.momentum_transfer import MomentumTransfer
    from xlb.operator.macroscopic import Macroscopic
    from xlb.operator.stepper import IncompressibleNavierStokesStepper
    from xlb.precision_policy import PrecisionPolicy

    collision = str(params.get("collision", "KBC"))
    precision = PrecisionPolicy.FP32FP32
    velocity_set = (xlb.velocity_set.D3Q27 if collision == "KBC" else xlb.velocity_set.D3Q19)(precision, ComputeBackend.WARP)
    xlb.init(velocity_set=velocity_set, default_backend=ComputeBackend.WARP, default_precision_policy=precision)

    shape = tuple(int(v) for v in params["grid"])
    u = float(params["lattice_speed"])
    body_length = int(params["body_length_cells"])
    nu = u * body_length / float(params["reynolds"])
    omega = 1.0 / (3.0 * nu + 0.5)
    centre = np.array([int(params["body_centre_x"]), shape[1] // 2, shape[2] // 2])
    offset = centre - np.array(occ.shape) // 2
    idx = np.argwhere(occ) + offset
    if idx.min() < 1 or (idx >= np.array(shape) - 1).any():
        raise SystemExit(f"body does not fit the tunnel: {idx.min(axis=0)} .. {idx.max(axis=0)} in {shape}")
    body_indices = [idx[:, i].tolist() for i in range(3)]

    grid = grid_factory(shape, compute_backend=ComputeBackend.WARP)
    box = grid.bounding_box_indices()
    bc_inlet = EquilibriumBC(rho=1.0, u=(u, 0.0, 0.0), indices=box["left"])
    bc_outlet = EquilibriumBC(rho=1.0, u=(u, 0.0, 0.0), indices=box["right"])
    bc_body = HalfwayBounceBackBC(indices=body_indices)
    stepper = IncompressibleNavierStokesStepper(omega, grid, [bc_inlet, bc_outlet, bc_body], collision_type=collision)

    initializer = None
    if bool(params.get("init_uniform", False)):
        def initializer(grid_, vs, pp, backend):
            f = grid_.create_field(cardinality=vs.q, dtype=pp.store_precision)
            u_field = grid_.create_field(cardinality=vs.d, dtype=pp.store_precision)
            u_np = u_field.numpy()
            u_np[0] = u
            u_field = wp.array(u_np, dtype=u_field.dtype, device=u_field.device)
            return initialize_eq(f, grid_, vs, pp, backend, u=u_field)
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields(initializer=initializer)
    momentum = MomentumTransfer(bc_body, compute_backend=ComputeBackend.WARP)

    steps = int(params["steps"])
    sample_every = int(params.get("sample_every", 100))
    q_area = 0.5 * u * u * float(params["reference_area_cells"])
    samples = []
    finite = True
    wp.synchronize()
    t0 = time.time()
    for step in range(steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, step)
        f_0, f_1 = f_1, f_0
        if (step + 1) % sample_every == 0:
            force = np.asarray(momentum(f_0, f_1, bc_mask, missing_mask), dtype=float)
            if not np.isfinite(force).all():
                finite = False
                break
            samples.append([step + 1, force[0] / q_area, force[1] / q_area, force[2] / q_area])
    wp.synchronize()
    wall = time.time() - t0

    macro = Macroscopic(compute_backend=ComputeBackend.WARP)
    rho_f = grid.create_field(cardinality=1, dtype=DefaultConfig.default_precision_policy.store_precision)
    u_f = grid.create_field(cardinality=3, dtype=DefaultConfig.default_precision_policy.store_precision)
    rho_f, u_f = macro(f_0, rho_f, u_f)
    rho = rho_f.numpy()[0]
    speed = np.sqrt((u_f.numpy() ** 2).sum(axis=0))

    arr = np.array(samples) if samples else np.zeros((0, 4))
    n = len(arr)
    tail = arr[int(n * (1 - float(params.get("average_fraction", 0.4)))):] if n else arr
    quarters = np.array_split(tail, 4) if len(tail) >= 4 else [tail]
    result = {
        "finite": finite and n > 0,
        "drag_coefficient": float(tail[:, 1].mean()) if len(tail) else None,
        "lift_coefficient": float(tail[:, 2].mean()) if len(tail) else None,
        "side_force_coefficient": float(tail[:, 3].mean()) if len(tail) else None,
        "drag_std": float(tail[:, 1].std()) if len(tail) else None,
        "lift_std": float(tail[:, 2].std()) if len(tail) else None,
        "drag_quarters": [round(float(q[:, 1].mean()), 4) for q in quarters if len(q)],
        "lift_quarters": [round(float(q[:, 2].mean()), 4) for q in quarters if len(q)],
        "steps_done": int(arr[-1, 0]) if n else 0, "steps": steps, "omega": omega, "tau": 1.0 / omega,
        "body_voxels": int(occ.sum()), "grid": list(shape), "collision": collision,
        "rho_min": float(np.nanmin(rho)), "rho_max": float(np.nanmax(rho)), "max_speed": float(np.nanmax(speed)),
        "wall_seconds": round(wall, 1), "mlups": round(float(np.prod(shape)) * max(int(arr[-1, 0]) if n else 0, 1) / wall / 1e6, 1),
        "series": arr[:, :3].round(5).tolist(),
    }
    json.dump(result, open(args.out, "w"))
    print(json.dumps({k: result[k] for k in ("finite", "drag_coefficient", "lift_coefficient", "wall_seconds")}))


if __name__ == "__main__":
    main()
