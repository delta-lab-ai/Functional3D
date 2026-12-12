#!/usr/bin/env bash
# Build the patched pysplishsplash module in place.
#
# Only the Python module and the resource-copy targets are built: the GUI tools
# link against the system X11, which the conda toolchain cannot resolve on this
# cluster, and nothing in this project uses them.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
OUT_DIR="${HERE}/build/lib.linux-x86_64-cpython-310"
JOBS="${JOBS:-24}"

mkdir -p "${HERE}/build"
cd "${HERE}/build"
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_PYTHON_BINDINGS=On \
  -DPYBIND11_FINDPYTHON=On \
  -DPython_EXECUTABLE="${PYTHON_BIN}" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="${OUT_DIR}"
make -j"${JOBS}" pysplishsplash CopyEmitterModels CopySPlisHSPlasHShaders CopyPBDShaders
echo "built: ${OUT_DIR}"
