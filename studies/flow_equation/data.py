"""Fixed train / validation / test points per surface, sampled independently and uniformly by area."""
import torch
from surfaces import NAMES, PARTS, sample, Embedding

SIZES = {"train": 2000, "val": 1000, "test": 1000}


def load(name, parts=("train", "val", "test")):
    emb, out = Embedding(), {}
    for p in parts:
        u, v, X, y, part = sample(name, SIZES[p], 100 * NAMES.index(name) + {"train": 1, "val": 2, "test": 3}[p])
        h = X @ emb.Q.T + emb.amp * torch.tanh(X @ emb.B.T + emb.c)
        out[p] = {"u": u, "v": v, "part": part, "y": y, "h": h}
    return out
