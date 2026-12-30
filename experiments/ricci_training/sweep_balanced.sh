#!/bin/bash
# Rerun of CE vs the three CE + Ricci-type terms with gradient balancing (lam = gradient-norm
# ratio to CE) and the same batch size for every arm. CPU only, 5 x 2 threads. Resumable.
# usage: sweep_balanced.sh   (env: SEEDS, SIZES, DATASETS, OUT override the defaults)
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
OUT=${OUT:-results/ricci_training_bal}
COMMON="--balance --batch 512 --ricci_batch 512 --threads 2 --quiet --light --out $OUT --k_train 25 --mode corr --curv approx_orc --steps 1000 --stop_acc 101"
jobs=()
for seed in ${SEEDS:-0 1 2 3 4 5 6 7 8 9}; do
  for ds in ${DATASETS:-circles 4circles cylinders tori mnist17}; do
    for n in ${SIZES:-16 32 64 128 256 1000}; do
      J="--dataset $ds --seed $seed --n_train $n"
      jobs+=("$J --arm ce")
      for lam in 0.1 0.5; do
        for arm in ce_ricci_label ce_ricci_sched ce_bridge; do jobs+=("$J --arm $arm --lam $lam"); done
      done
    done
  done
done
printf "%s\n" "${jobs[@]}" | xargs -P 5 -I{} sh -c "$PY experiments/ricci_training/run.py $COMMON {} || echo FAILED {}"
echo "SWEEP DONE $(find $OUT -name 'seed*.json' | wc -l) / ${#jobs[@]}"
