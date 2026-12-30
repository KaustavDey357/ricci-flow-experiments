#!/bin/bash
# Whole study, two single-thread workers. Rerun after any stop: finished texts are skipped.
cd /mnt/c/Users/Kaustav/Desktop/ricciflow/attention_curvature; . ./env.sh
exec 9>~/.attention_curvature.lock; flock -n 9 || { echo "already running"; exit 1; }
echo "START $(date)"
printf '%s\n' gpt2 pythia-s1-143000 pythia-s2-143000 pythia-s3-143000 pythia-s1-0 pythia-s2-0 pythia-s3-0 deit-small deit-tiny pythia-s1-4000 pythia-s2-4000 pythia-s3-4000 |
  xargs -P 2 -I{} $PY measure.py {} 30 2>&1 | grep -v "Loading weights"
for m in gpt2 pythia-s1-143000 pythia-s2-143000 pythia-s3-143000; do
  flock ~/.ricciflow_gpu.lock $PY heads.py $m 2>&1 | tr '\r' '\n' | grep -v "Loading weights"
done
[ "$(ls results/flow/*/*.npz | grep -vc tmp)" = 720 ] && [ "$(ls results/heads/*.npz | wc -l)" = 4 ] && echo "ALL_DONE $(date)" || echo "INCOMPLETE $(date)"
