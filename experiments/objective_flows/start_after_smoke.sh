#!/bin/bash
# Waits for the smoke test and starts the real runs only if all 11 settings finished without failing.
cd "$(dirname "$0")"; R=~/objective_flows_runs
until grep -q "SMOKE FINISHED" $R/smoke.log; do sleep 20; done
n=$(ls $R/smoke/*/*seed999/done.json 2>/dev/null | wc -l); bad=$(grep -l '"failed"' $R/smoke/*/*seed999/done.json 2>/dev/null | wc -l)
if [ "$n" = 11 ] && [ "$bad" = 0 ]; then echo "smoke test passed $(date)"; exec bash run_all.sh; fi
echo "SMOKE TEST NOT CLEAN: $n of 11 finished, $bad failed; real runs not started"
