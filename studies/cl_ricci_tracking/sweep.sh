#!/bin/bash
# Tuning (seed 100) -> choose strengths -> final runs (seeds 0 1 2). Resumable: finished runs are skipped.
D=$(cd "$(dirname "$0")" && pwd); R=$D/results; PY=$HOME/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p $R; cd $D
{
for ds in mnist fmnist cifar10; do
  for s in 1 10 100 1000 10000 100000; do echo "$ds ewc $s"; done
  for s in 0.01 0.1 1 10 100; do echo "$ds si $s"; done
  for s in 0.1 0.3 1 3 10; do echo "$ds lwf $s"; done
done
} | xargs -P 2 -L 1 bash -c 'nice -n 5 '$PY' run.py --dataset $0 --method $1 --strength $2 --seed 100 --no_flow --out results/tuning || echo "FAILED $0 $1 $2"'
$PY select_strength.py || exit 1
echo "TUNING DONE $(date)"
for seed in 0 1 2; do for ds in mnist fmnist cifar10; do for m in finetune ewc si lwf er agem joint; do
  s=$($PY -c "import json;print(json.load(open('results/chosen_strengths.json')).get('$ds $m',0))"); echo "$ds $m $s $seed"
done; done; done | xargs -P 2 -L 1 bash -c 'nice -n 5 '$PY' run.py --dataset $0 --method $1 --strength $2 --seed $3 --out results/final || echo "FAILED $0 $1 $2 $3"'
echo "FINAL DONE $(date)"
