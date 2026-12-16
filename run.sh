#!/bin/bash
# Runs a script with the shared environment (read only) plus this study's own extra packages, on 2 threads.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$HOME/envs/flow_robustness_extra
exec nice -n 10 ~/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python "$@"
