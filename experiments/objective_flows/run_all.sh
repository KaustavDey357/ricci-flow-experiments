#!/bin/bash
# Settings trials (seed 100), selection, then 3 untrained + 30 final networks. Safe to start again at any time:
# finished runs are skipped and an interrupted run continues from its last checkpoint. One GPU turn per run.
cd "$(dirname "$0")/../.."; R=~/objective_flows_runs; mkdir -p $R; P=~/projects/Ricci-Flow_Feature-Geometry/.venv/bin/python
exec 9>$R/.driver.lock; flock -n 9 || { echo "driver already running"; exit 0; }
echo $$ > $R/driver.pid
stopped() { [ -f $R/STOP ] && { echo "### stopped on request $(date)"; exit 0; }; return 0; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
run() { # done-file, then train.py arguments; three tries, then move on and say so
  local f=$1; shift
  for try in 1 2 3; do
    stopped; [ -f "$f" ] && return 0
    flock ~/.ricciflow_gpu.lock nice -n 5 $P -u experiments/objective_flows/train.py "$@" 9>&-; sleep 10
  done
  [ -f "$f" ] || echo "RUN FAILED 3 TIMES: $*"
}
echo "### driver started $(date)"
# the three short trials of one loss share one GPU turn (about 20 minutes; agreed with the coordinator 2026-12-17)
for s in ce simclr vicreg ae reg; do for try in 1 2 3; do
  stopped; [ "$(ls $R/tuning/$s/lr{0.03,0.1,0.3}_seed100/done.json 2>/dev/null | wc -l)" = 3 ] && break
  flock ~/.ricciflow_gpu.lock bash -c 'for lr in 0.1 0.03 0.3; do nice -n 5 "$1" -u experiments/objective_flows/train.py --setting "$2" --seed 100 --lr $lr --epochs 15 --no_flow --out "$3"; done' _ $P $s $R/tuning 9>&-
  sleep 10
done; done
[ -f $R/selected_lr.json ] || $P experiments/objective_flows/select_lr.py $R || { echo "SELECTION FAILED"; exit 1; }
for seed in 0 1 2; do for s in untrained ce simclr vicreg ae reg ce_randlab simclr_randpair mix50 mix25 mix75; do
  lr=$($P -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" $R/selected_lr.json $s)
  run $R/final/$s/seed$seed/done.json --setting $s --seed $seed --lr $lr --epochs 50 --out $R/final
done; done
echo "### ALL RUNS FINISHED $(ls $R/final/*/seed*/done.json | wc -l) of 33 $(date)"
