#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
# Resumable: tune, then final runs. The GPU lock is released between turns so the other studies alternate.
cd "$(dirname "$0")"; mkdir -p results/tune results/final; L=$GPU_LOCK
exec 9> ~/.ricci_pointcloud_sweep.lock; flock -n 9 || { echo "sweep already running"; exit 1; }
ARMS="none ricci uniform shuffled flipped random"
for t in denoise complete; do for a in $ARMS; do
  [ $(ls results/tune/${t}_${a}_*.json 2>/dev/null | wc -l) -ge 4 ] && continue
  echo "$(date '+%F %T') tune $t $a"; flock $L bash tune_arm.sh $t $a 9>&-; [ $? = 137 ] && { echo "STOPPED: a run was killed from outside $(date '+%F %T')"; exit 1; }; sleep 3
done; done
for s in 0 1 2; do for t in denoise complete; do for a in $ARMS; do
  o=results/final/${t}_${a}_seed$s; [ -f $o.json ] && continue
  [ $(ls results/tune/${t}_${a}_*.json 2>/dev/null | wc -l) -ge 4 ] || { echo "SKIP $o: tuning incomplete"; continue; }
  echo "$(date '+%F %T') $o"; flock $L ./run.sh train.py --out $o --task $t --arm $a --seed $s $(./run.sh pick.py $t $a) > $o.log 2>&1 9>&-; c=$?; [ $c = 137 ] && { echo "STOPPED: a run was killed from outside $(date '+%F %T')"; exit 1; }; [ $c = 0 ] || echo "FAILED $o"; tail -n 1 $o.log; sleep 3
done; done; done
echo "SWEEP ENDED $(date '+%F %T'): $(ls results/final/*.json | wc -l) of 36 final runs saved"
