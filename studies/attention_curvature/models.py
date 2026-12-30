"""Loading pretrained models and pulling out, per block: raw states, normed states, attention."""
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, ViTForImageClassification

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/attention_curvature")
LANG = ["gpt2"] + [f"pythia-s{s}-{t}" for s in (1, 2, 3) for t in (143000, 0, 4000)]
VIS = ["deit-tiny", "deit-small"] + [f"deit-untrained-{s}" for s in (1, 2, 3)]


def load(name):
    p = f"{BASE}/models/{name}"
    cls = ViTForImageClassification if name in VIS else AutoModelForCausalLM
    return cls.from_pretrained(p, attn_implementation="eager", weights_only=True, dtype=torch.float32).eval()


def parts(model):
    """(blocks, norm in front of each attention + final norm, attention output projections)"""
    if hasattr(model, "transformer"):
        b = model.transformer.h
        return b, [x.ln_1 for x in b] + [model.transformer.ln_f], [x.attn.c_proj for x in b]
    if hasattr(model, "gpt_neox"):
        b = model.gpt_neox.layers
        return b, [x.input_layernorm for x in b] + [model.gpt_neox.final_layer_norm], [x.attention.dense for x in b]
    v = model.vit
    b = v.encoder.layer if hasattr(v, "encoder") else v.layers
    return b, [x.layernorm_before for x in b] + [v.layernorm], None


@torch.no_grad()
def states(model, inputs):
    """raw, normed: (layers+1, tokens, dim); attention: (layers, heads, tokens, tokens). One input at a time."""
    _, norms, _ = parts(model)
    raw, nrm = [None] * len(norms), [None] * len(norms)
    def hook(l):
        def f(m, i, o): raw[l], nrm[l] = i[0][0].double().numpy().copy(), o[0].double().numpy().copy()
        return f
    hs = [m.register_forward_hook(hook(l)) for l, m in enumerate(norms)]
    out = model(**inputs, output_attentions=True)
    for h in hs: h.remove()
    A = np.stack([a[0].double().numpy() for a in out.attentions])
    return np.stack(raw), np.stack(nrm), A / A.sum(-1, keepdims=True)


def articles(split):
    """WikiText articles of one split, as whole texts."""
    import pandas as pd
    t = pd.read_parquet(f"{BASE}/data/wikitext-103-raw-v1/{split}-00000-of-00001.parquet")["text"].tolist()
    arts, cur = [], []
    for line in t:
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            if cur: arts.append("\n".join(cur))
            cur = []
        elif s: cur.append(s)
    if cur: arts.append("\n".join(cur))
    return arts


def windows(name, split, n, length=128, seed=0, per_article=1):
    """Token windows, one per article by default so that texts are independent."""
    import logging; logging.getLogger("transformers").setLevel(logging.ERROR)
    tok = AutoTokenizer.from_pretrained(f"{BASE}/models/{name}")
    r, out = np.random.default_rng(seed), []
    ids = [np.array(tok(a)["input_ids"]) for a in articles(split)]
    ids = [x for x in ids if len(x) >= length]
    for _ in range(per_article):
        for k in r.permutation(len(ids)):
            s = r.integers(0, len(ids[k]) - length + 1); out.append(ids[k][s:s + length])
    return np.array(out[:n])


def image_paths():
    import glob
    return sorted(glob.glob(f"{BASE}/data/imagenette2-160/val/*/*.JPEG"))


SYN = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
       "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}


def images(split, per_class):
    """Balanced Imagenette validation images; explore and confirm never share an image."""
    from PIL import Image
    r = np.random.default_rng(0); by = {}
    for p in image_paths(): by.setdefault(p.split("/")[-2], []).append(p)
    X, y = [], []
    for c, ps in sorted(by.items()):
        ps = [ps[i] for i in r.permutation(len(ps))]; h = len(ps) // 2
        for p in (ps[:h] if split == "validation" else ps[h:])[:per_class]:
            im = Image.open(p).convert("RGB"); s = 256 / min(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
            a, b = (im.width - 224) // 2, (im.height - 224) // 2
            X.append(np.asarray(im.crop((a, b, a + 224, b + 224)), np.float32) / 255); y.append(SYN[c])
    X = (np.array(X) - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.tensor(X.transpose(0, 3, 1, 2), dtype=torch.float32), np.array(y)
