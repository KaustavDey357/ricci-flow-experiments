. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY="nice -n 10 $ROOT/runs/attention_curvature/venv/bin/python"   # this study has its own environment, see setup.sh
