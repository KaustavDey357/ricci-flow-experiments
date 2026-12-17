#!/bin/bash
# Part B, 12 networks, seeds 0-2. Finished runs are skipped and interrupted ones resume. One GPU lock per run.
cd "$(dirname "$0")"
for seed in 0 1 2; do for arm in standard adv8 noise adv4; do
  flock ~/.ricciflow_gpu.lock bash run.sh -u train_b.py $arm $seed || echo "FAILED $arm $seed"
done; done
echo SWEEP FINISHED
