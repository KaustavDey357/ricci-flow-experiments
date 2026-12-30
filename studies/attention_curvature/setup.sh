#!/bin/bash
# Own environment (shared packages are read from the repo venv, which is not modified) and all downloads. Safe to rerun.
set -eo pipefail
R=~/projects/Ricci-Flow_Feature-Geometry/.venv; B=~/attention_curvature; mkdir -p $B/data $B/models; cd $B
[ -d venv ] || ~/.local/bin/uv venv -q -p $R/bin/python venv
echo "$($R/bin/python -c 'import site;print(site.getsitepackages()[0])')" > $(venv/bin/python -c 'import site;print(site.getsitepackages()[0])')/shared.pth
UV_HTTP_TIMEOUT=300 ~/.local/bin/uv pip install -q -p venv "numpy==2.3.2" transformers pyarrow pandas
venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
import os
B=os.path.expanduser("~/attention_curvature")
cfg=["config.json","tokenizer*","vocab.json","merges.txt","special_tokens_map.json","preprocessor_config.json"]
snapshot_download("openai-community/gpt2",allow_patterns=cfg+["model.safetensors"],local_dir=f"{B}/models/gpt2")
for m in ("tiny","small"): snapshot_download(f"facebook/deit-{m}-patch16-224",allow_patterns=cfg+["pytorch_model.bin"],local_dir=f"{B}/models/deit-{m}")
for s in (1,2,3):
    for t in (0,4000,143000): snapshot_download(f"EleutherAI/pythia-160m-seed{s}",revision=f"step{t}",allow_patterns=cfg+["pytorch_model.bin"],local_dir=f"{B}/models/pythia-s{s}-{t}")
for f in ("test","validation"): hf_hub_download("Salesforce/wikitext",f"wikitext-103-raw-v1/{f}-00000-of-00001.parquet",repo_type="dataset",local_dir=f"{B}/data")
PY
[ -d data/imagenette2-160 ] || { curl -fL --retry 4 -o data/im.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz && tar xzf data/im.tgz -C data && rm data/im.tgz; }
du -sh models/* data/*; echo SETUP_DONE
