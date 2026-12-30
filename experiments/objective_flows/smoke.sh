#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
# Every setting for 2 short epochs, with measurement. Each run takes its own turn on the shared GPU.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; P=$PY
for s in untrained mix50 ae; do flock $GPU_LOCK nice -n 5 $P -u experiments/objective_flows/train.py --setting $s --seed 999 --epochs 2 --max_steps 30 --out $ROOT/runs/objective_flows/smoke; done
for s in ce simclr vicreg reg ce_randlab simclr_randpair mix25 mix75; do flock $GPU_LOCK nice -n 5 $P -u experiments/objective_flows/train.py --setting $s --seed 999 --epochs 2 --max_steps 30 --no_flow --out $ROOT/runs/objective_flows/smoke; done
echo SMOKE FINISHED
