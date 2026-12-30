#!/bin/bash
# Resumable: finished networks are skipped. Two workers, one CPU thread each.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=~/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python
mkdir -p results
for w in 0 1; do nice -n 5 $P -W ignore curvature_topology/run.py "${1:-main}" $w 2 >> results/log_$w.txt 2>&1 & done; wait
