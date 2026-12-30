#!/bin/bash
# Runs one network at a time on 2 threads. Resumable: finished runs are skipped. Main arms come first.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PY=$HOME/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python
exec 9>/tmp/flow_equation.lock; flock -n 9 || { echo "already running"; exit 0; }
for arms in "res01 plain res05 res1" "res1_d5 res01_softplus plain_softplus res01_relu plain_relu res01_randlab plain_randlab" "res01_d50"; do
 for seed in 0 1 2; do for arm in $arms; do for s in sphere torus linked_tori swiss_roll; do
  [ -f results/runs/${s}__${arm}__${seed}.json ] || nice -n 5 $PY run.py $s $arm $seed || echo "FAILED $s $arm $seed"
 done; done; done
done
echo "SWEEP DONE $(date)"
