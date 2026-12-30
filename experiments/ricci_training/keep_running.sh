#!/bin/bash
# Re-runs a resumable sweep script until it reports every run finished (at most 5 attempts).
# Usage: keep_running.sh <sweep script> <log file>
SCRIPT="$1"; LOG="$2"
for attempt in 1 2 3 4 5; do
  echo "=== attempt $attempt $(date -u)" >> "$LOG"
  bash "$SCRIPT" >> "$LOG" 2>&1
  last=$(grep "SWEEP DONE" "$LOG" | tail -1)
  done_n=$(echo "$last" | awk '{print $3}'); total=$(echo "$last" | awk '{print $5}')
  [ -n "$done_n" ] && [ "$done_n" = "$total" ] && { echo "=== ALL COMPLETE $(date -u)" >> "$LOG"; exit 0; }
done
echo "=== GAVE UP $(date -u)" >> "$LOG"
