#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
# Stops Idea 1 completely and nothing else. Start again with start.ps1; interrupted runs continue from their last checkpoint.
R=$ROOT/runs/objective_flows; touch $R/STOP; p=$(cat $R/driver.pid 2>/dev/null)
if [ -n "$p" ] && grep -qa "objective_flows/run_all.sh" /proc/$p/cmdline 2>/dev/null; then kill -TERM -- -$p; sleep 3; kill -KILL -- -$p 2>/dev/null; echo "Idea 1 stopped"; else echo "Idea 1 was not running"; fi
