#!/bin/bash
# Every setting for 2 short epochs, with measurement. Each run takes its own turn on the shared GPU.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; P=~/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python
for s in untrained mix50 ae; do flock ~/.ricciflow_gpu.lock nice -n 5 $P -u experiments/objective_flows/train.py --setting $s --seed 999 --epochs 2 --max_steps 30 --out ~/objective_flows_runs/smoke; done
for s in ce simclr vicreg reg ce_randlab simclr_randpair mix25 mix75; do flock ~/.ricciflow_gpu.lock nice -n 5 $P -u experiments/objective_flows/train.py --setting $s --seed 999 --epochs 2 --max_steps 30 --no_flow --out ~/objective_flows_runs/smoke; done
echo SMOKE FINISHED
