#!/bin/bash
# Small CNN: CE + 0.5 bridge (last three layers) vs CE on the paper's harder real pairs, same seeds and subsets as sweep_real.sh. CPU only, 5 x 2 threads. Resumable.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
OUT=results/ricci_training_real_cnn
COMMON="--model cnn --first_layer 3 --balance --batch 512 --ricci_batch 512 --threads 2 --quiet --light --out $OUT --k_train 25 --mode corr --curv approx_orc --steps 1000 --stop_acc 101"
for seed in ${SEEDS:-300 301 302}; do for ds in fmnist57 fmnist36 cifar01; do for n in 16 32 64 256 1000; do
  echo "--dataset $ds --seed $seed --n_train $n --arm ce"
  echo "--dataset $ds --seed $seed --n_train $n --arm ce_bridge --lam 0.5"
done; done; done | xargs -P 5 -I{} sh -c ".venv/bin/python experiments/ricci_training/run.py $COMMON {} || echo FAILED {}"
echo "SWEEP DONE $(find $OUT -name 'seed*.json' | wc -l)"
