#!/bin/bash
# Students copying a teacher's Ricci flow, 3 seeds. CPU only, 3 workers x 2 threads. Resumable.
# Settings (tau, steps) were chosen on circles seed 900 by the label-free matching loss.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=
pass() { for s in ${SEEDS:-0 1 2}; do for d in circles 4circles cylinders tori mnist17; do echo "--dataset $d --seed $s"; done; done |
  xargs -P 3 -I{} sh -c ".venv/bin/python experiments/ricci_training/flow_match.py --steps 1000 --tau 0.03 --threads 2 {} --arms $1 || echo FAILED {}"; }
pass "edge:ce edge0:ce shuf:ce edge:rand edge0:rand dist:ce"
echo "PASS 1 DONE"
pass "curv:ce curv:rand both:ce"
pass "curvshuf:ce"
echo "SWEEP DONE $(find results/flow_match -name '*_seed*.json' | wc -l) / 165"
