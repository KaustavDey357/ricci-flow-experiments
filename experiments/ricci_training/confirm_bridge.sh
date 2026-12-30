#!/bin/bash
# Confirmation: CE + 0.5 bridge vs CE at 16-64 points on new seeds (not used in any earlier run).
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
OUT=results/ricci_training_confirm
COMMON="--balance --batch 512 --ricci_batch 512 --threads 2 --quiet --light --out $OUT --k_train 25 --mode corr --curv approx_orc --steps 1000 --stop_acc 101"
for seed in ${SEEDS:-200 201 202}; do for ds in circles 4circles cylinders tori mnist17; do for n in 16 32 64; do
  echo "--dataset $ds --seed $seed --n_train $n --arm ce"
  echo "--dataset $ds --seed $seed --n_train $n --arm ce_bridge --lam 0.5"
done; done; done | xargs -P 5 -I{} sh -c ".venv/bin/python experiments/ricci_training/run.py $COMMON {} || echo FAILED {}"
echo "SWEEP DONE $(find $OUT -name 'seed*.json' | wc -l)"
