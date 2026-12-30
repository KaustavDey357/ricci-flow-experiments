#!/bin/bash
. "$(dirname "$(readlink -f "$0")")/../../env.sh"
# Runs a script with the shared environment (read only) plus this study's own extra packages, on 2 threads.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec nice -n 10 $PY "$@"
