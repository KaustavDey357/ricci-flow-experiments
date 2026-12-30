#!/bin/bash
# The four short tuning settings of one arm, back to back (about as long as one final run). Call under the GPU lock.
cd "$(dirname "$0")"; t=$1; a=$2; S="--task $t --arm $a --seed 100 --steps 1000"; P=results/tune/${t}_$a; r=0
one() { o=$1; shift; [ -f $o.json ] && return; ./run.sh train.py --out $o $S "$@" > $o.log 2>&1 ; c=$?; [ $c = 137 ] && { echo "KILLED $o"; exit 137; }; [ $c = 0 ] || { echo "FAILED $o"; r=1; }; tail -n 1 $o.log; }
if [ $a = none ]; then for lr in 5e-4 1e-3 2e-3 3e-3; do one ${P}_lr$lr --lr $lr; done
else for lr in 1e-3 3e-3; do for e in 0.1 0.5; do one ${P}_lr${lr}_eta$e --lr $lr --eta0 $e; done; done; fi
exit $r
