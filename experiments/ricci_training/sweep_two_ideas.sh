#!/bin/bash
# Idea 1 (scheduled Ricci term on mid/late layers) and idea 2 (curvature-guided contrastive
# loss on bridge edges) vs CE. Same sizes, datasets, seeds, steps and output dir as
# sweep_learning_curve.sh, so the CE runs there are the paired baseline.
# CPU only, 5 workers x 2 threads = 10 threads. Resumable.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
OUT=results/ricci_training_lc
COMMON="--threads 2 --quiet --light --out $OUT --k_train 25 --ricci_batch 512 --curv approx_orc --steps 1000 --stop_acc 101"
jobs=()
for seed in 0 1 2 3 4 5 6 7 8 9; do
  for ds in circles 4circles cylinders tori mnist17; do
    if [ "$ds" = mnist17 ]; then sizes="16 32 64 128 256 1024"; else sizes="16 32 64 128 256 1000"; fi
    for n in $sizes; do
      J="--dataset $ds --seed $seed --n_train $n"
      jobs+=("$J --arm ce")  # already done by the learning-curve sweep; skipped
      for lam in 0.1 1; do
        jobs+=("$J --arm ce_ricci_sched --lam $lam")
        jobs+=("$J --arm ce_bridge --lam $lam")
      done
    done
  done
done
printf "%s\n" "${jobs[@]}" | xargs -P 5 -I{} sh -c "$PY experiments/ricci_training/run.py $COMMON {} || echo FAILED {}"
echo "SWEEP DONE $(find $OUT -path '*ceRS_*' -name '*.json' -o -path '*ceB_*' -name '*.json' | wc -l) / $(( ${#jobs[@]} * 4 / 5 ))"
