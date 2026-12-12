# Local patch to SPlisHSPlasH

39 added lines across 7 files, on top of SPlisHSPlasH 2.16.0.  They expose the
reaction force and torque on a boundary model to Python: the dynamic boundary
simulator consumes and clears the accumulated reaction force after every step,
so a headless caller reading the boundary model afterwards sees zeros.

The simulations of this repository (container, vessel, pipe, everyday object) do
not read these forces; the wind tunnel runs in XLB.  The patch is kept so that the
vendored solver is the one all results were produced with.

| File | Change |
|---|---|
| `SPlisHSPlasH/BoundaryModel.{h,cpp}` | add `m_lastForce` / `m_lastTorque` and their getters |
| `Simulator/SimulatorBase.cpp` | populate them before the accumulator is cleared |
| `Simulator/PositionBasedDynamicsWrapper/PBDBoundarySimulator.cpp` | same, for the PBD path |
| `pySPlisHSPlasH/BoundaryModelModule.cpp` | expose both getters to Python |
| `pySPlisHSPlasH/SimulationModule.cpp`, `CMakeLists.txt` | binding and build glue |

The patch does not change solver order; it only keeps a copy.

## Building

    bash third_party/splishsplash/build.sh

produces `build/lib.linux-x86_64-cpython-310/pysplishsplash*.so`, which is what
`paths.splishsplash_python_lib` in `configs/base.yaml` points at.  The build
directory is machine-specific and gitignored.
