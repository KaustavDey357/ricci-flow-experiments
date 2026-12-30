#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
# Pilot on seed 100. The GPU lock is taken for one training run at a time.
cd "$(dirname "$0")"
for arm in standard adv8; do
  flock $GPU_LOCK bash run.sh -u train_b.py $arm 100
done
echo PILOT FINISHED
