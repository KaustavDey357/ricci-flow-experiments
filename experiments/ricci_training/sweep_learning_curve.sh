#!/bin/bash
# Learning curve: CE vs CE + label-informed Ricci at small training-set sizes (binary).
# CPU only, 5 workers x 2 threads = 10 threads. Resumable: finished runs are skipped,
# so re-running this script after a sleep/reboot continues where it stopped.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
OUT=results/ricci_training_lc
COMMON="--threads 2 --quiet --light --out $OUT --k_train 25 --ricci_batch 512 --mode corr --curv approx_orc --steps 1000 --stop_acc 101"
jobs=()
for seed in 0 1 2 3 4 5 6 7 8 9; do
  for ds in circles 4circles cylinders tori mnist17; do
    if [ "$ds" = mnist17 ]; then sizes="16 32 64 128 256 1024"; else sizes="16 32 64 128 256 1000"; fi
    for n in $sizes; do
      J="--dataset $ds --seed $seed --n_train $n"
      jobs+=("$J --arm ce")
      for lam in 0.01 0.1 1; do jobs+=("$J --arm ce_ricci_label --lam $lam"); done
      jobs+=("$J --arm ricci_label")
    done
  done
done
printf "%s\n" "${jobs[@]}" | xargs -P 5 -I{} sh -c "$PY experiments/ricci_training/run.py $COMMON {} || echo FAILED {}"
echo "SWEEP DONE $(find $OUT -name '*.json' | wc -l) / ${#jobs[@]}"
