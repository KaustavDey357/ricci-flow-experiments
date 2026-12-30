#!/bin/bash
# Waits for the learning-curve sweep to end, then runs the two-ideas sweep (resumable).
cd "$(dirname "$0")/../.."
until grep -qE "ALL COMPLETE|GAVE UP" results/ricci_training_lc/sweep.log 2>/dev/null; do sleep 60; done
bash experiments/ricci_training/keep_running.sh experiments/ricci_training/sweep_two_ideas.sh results/ricci_training_lc/sweep_two_ideas.log
