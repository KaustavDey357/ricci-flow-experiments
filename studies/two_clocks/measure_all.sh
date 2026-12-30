#!/bin/bash
# Measures finished final runs as they appear; safe to restart. Ends when all 24 are measured.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1; P=$HOME/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python
exec 9>results/.measure.lock; flock -n 9 || { echo "already running"; exit 0; }
while [ "$(ls results/final/*/seed*/measured 2>/dev/null | wc -l)" -lt 24 ]; do
  for d in results/final/*/seed*; do
    [ -f $d/done.json ] && [ ! -f $d/measured ] && nice -n 10 $P measure.py $d && touch $d/measured
  done; sleep 120
done; echo "ALL MEASURED $(date)"
