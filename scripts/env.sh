# Environment for every entry point.  Source it inside the Python environment, do not execute it:
#
#   source scripts/env.sh
#
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export ATTN_BACKEND=xformers
export SPARSE_ATTN_BACKEND=xformers
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENCV_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
