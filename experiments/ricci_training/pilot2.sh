#!/bin/bash
# Pilot 2: k_train = k_eval = 50, longer training, three datasets. CPU only.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
R="experiments/ricci_training/run.py --out /tmp/rt_pilot2 --threads 3 --quiet --k_train 50 --steps 2000 --eval_every 200"
for ds in circles 4circles mnist17; do
  ( $PY $R --dataset $ds --arm ricci --mode corr
    $PY $R --dataset $ds --arm ricci --mode node_corr
    $PY $R --dataset $ds --arm random
    $PY $R --dataset $ds --arm ce ) &
done
wait
echo PILOT2 DONE
