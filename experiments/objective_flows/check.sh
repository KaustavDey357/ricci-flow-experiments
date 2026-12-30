#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
# One-line health check: prints state and progress. Exit 3 means it should be running but is not.
R=$ROOT/runs/objective_flows; n=$(ls $R/final/*/seed*/done.json 2>/dev/null | wc -l)
if [ "$n" -ge 33 ]; then echo "COMPLETE $n/33"; exit 0; fi
if [ -f $R/STOP ]; then echo "STOPPED ON REQUEST $n/33"; exit 0; fi
if pgrep -f objective_flows/run_all.sh >/dev/null; then echo "RUNNING $n/33, log last changed $(( ($(date +%s) - $(stat -c %Y $R/driver.log)) / 60 )) min ago, failures: $(grep -c 'RUN FAILED' $R/driver.log)"; exit 0; fi
echo "NOT RUNNING $n/33"; exit 3
