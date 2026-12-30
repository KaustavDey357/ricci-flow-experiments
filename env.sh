# Sourced by the run scripts. Override any of these in your shell before running.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${RICCI_PY:-$ROOT/.venv/bin/python}                      # Python that setup.sh installs
GPU_LOCK=${RICCI_GPU_LOCK:-$HOME/.ricciflow_gpu.lock}       # one GPU job at a time; use one lock file per GPU to run several
export ROOT PY GPU_LOCK RICCI_GPU_LOCK=$GPU_LOCK
mkdir -p "$ROOT/runs"
