#!/bin/bash
# usage: run.sh script.py [args]  -- WSL env, 2 threads, low priority
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
exec nice -n 10 ~/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python "$@"
