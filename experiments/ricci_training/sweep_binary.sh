#!/bin/bash
# Full binary sweep, CPU only (leaves the GPU to other work). Resumable: finished runs are skipped.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
OUT=results/ricci_training
COMMON="--threads 3 --quiet --out $OUT --k_train 25 --ricci_batch 512 --mode corr --curv approx_orc"
jobs=()
for seed in 0 1 2 3 4; do
  for ds in circles 4circles cylinders tori mnist17; do
    jobs+=("--dataset $ds --seed $seed --arm random")
    jobs+=("--dataset $ds --seed $seed --arm ce --steps 20000")
    jobs+=("--dataset $ds --seed $seed --arm ricci --steps 1000")
    jobs+=("--dataset $ds --seed $seed --arm ricci_label --steps 1000")
    for lam in 0 0.1 1; do
      jobs+=("--dataset $ds --seed $seed --arm ce_ricci --lam $lam --steps 1000 --stop_acc 101")
    done
  done
done
printf "%s\n" "${jobs[@]}" | xargs -P 4 -I{} sh -c "$PY experiments/ricci_training/run.py $COMMON {} || echo FAILED {}"
echo SWEEP DONE
