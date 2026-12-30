#!/bin/bash
# One-time setup on a Linux server: Python 3.12 environment in .venv, then MNIST, Fashion-MNIST and CIFAR-10 in data/.
# Needs uv (https://docs.astral.sh/uv/). uv picks the PyTorch build that fits the server's GPU driver. Safe to rerun.
set -eo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
export UV_HTTP_TIMEOUT=300
[ -d .venv ] || uv venv -p 3.12 .venv
uv pip install -p .venv --torch-backend=auto -r requirements.txt
[ "$1" = --no-data ] || .venv/bin/python - <<'PY'
from torchvision import datasets
for d in (datasets.MNIST, datasets.FashionMNIST, datasets.CIFAR10):
    for train in (True, False): d("data", train=train, download=True)
PY
.venv/bin/python -c "import torch, ot, sklearn, marimo; print('torch', torch.__version__, '| GPU visible:', torch.cuda.is_available(), '|', torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU only')"
command -v g++ >/dev/null || echo "Note: studies/idea3_topology also needs g++"
echo SETUP_DONE
