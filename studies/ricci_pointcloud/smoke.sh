#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
cd "$(dirname "$0")"; mkdir -p results/smoke
for t in denoise complete; do for a in none ricci shuffled random; do
timeout 900 flock $GPU_LOCK ./run.sh train.py --task $t --arm $a --seed 900 --lr 1e-3 --steps 101 --out results/smoke/${t}_$a 2>&1 | tail -n 4; done; done
