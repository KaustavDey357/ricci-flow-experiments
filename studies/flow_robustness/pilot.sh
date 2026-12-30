#!/bin/bash
# Pilot on seed 100. The GPU lock is taken for one training run at a time.
cd "$(dirname "$0")"
for arm in standard adv8; do
  flock ~/.ricciflow_gpu.lock bash run.sh -u train_b.py $arm 100
done
echo PILOT FINISHED
