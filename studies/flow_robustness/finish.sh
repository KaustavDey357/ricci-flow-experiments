#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
# CPU measurements while Part B trains, then the attacks once every network is done. Safe to rerun.
cd "$(dirname "$0")"
bash run.sh -u part_bcd.py local
bash run.sh -u part_bcd.py flow --watch && bash run.sh -u part_bcd.py smooth && bash run.sh -u part_bcd.py local && \
flock $GPU_LOCK bash run.sh -u part_bcd.py attack && echo ALL MEASUREMENTS DONE || echo FAILED
