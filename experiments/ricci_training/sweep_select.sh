#!/bin/bash
# Does curvature pick better pairs? Small CNN, new seeds: CE vs pushing the 25% most negatively curved,
# random, or closest bridges, or none (pull only).
# CPU only, 5 x 2 threads. Resumable.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
OUT=results/ricci_training_select
COMMON="--model cnn --first_layer 3 --balance --batch 512 --ricci_batch 512 --threads 2 --quiet --light --out $OUT --k_train 25 --curv approx_orc --steps 1000 --stop_acc 101"
for seed in ${SEEDS:-500 501 502}; do for ds in fmnist57 fmnist36 cifar01; do for n in 16 32 64; do
  J="--dataset $ds --seed $seed --n_train $n"
  echo "$J --arm ce"
  for sel in curv random closest none; do echo "$J --arm ce_bridge --lam 0.5 --select $sel"; done
done; done; done | xargs -P 5 -I{} sh -c ".venv/bin/python experiments/ricci_training/run.py $COMMON {} || echo FAILED {}"
echo "SWEEP DONE $(find $OUT -name 'seed*.json' | wc -l)"
