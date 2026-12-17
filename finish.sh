#!/bin/bash
# CPU measurements while Part B trains, then the attacks once every network is done. Safe to rerun.
cd "$(dirname "$0")"
bash run.sh -u part_bcd.py local
bash run.sh -u part_bcd.py flow --watch && bash run.sh -u part_bcd.py smooth && bash run.sh -u part_bcd.py local && \
flock ~/.ricciflow_gpu.lock bash run.sh -u part_bcd.py attack && echo ALL MEASUREMENTS DONE || echo FAILED
