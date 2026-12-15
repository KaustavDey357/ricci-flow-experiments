"""How often a kNN neighbour in raw input space has the same label (0.5 = chance), on the exact
training subsets and k used by the bridge loss."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load
from ricci_training import knn_adjacency
for ds in ["circles", "4circles", "cylinders", "tori", "mnist17", "fmnist57", "fmnist36", "cifar01"]:
    out = []
    for n in (16, 32, 64):
        v = []
        for seed in ((200, 201, 202) if ds in ("circles", "4circles", "cylinders", "tori", "mnist17") else (300, 301, 302)):
            X, y, _, _ = load(ds, seed)
            g = torch.Generator().manual_seed(10_000 + seed)
            sel = torch.cat([(i := (y == c).nonzero(as_tuple=True)[0])[torch.randperm(len(i), generator=g)[:n // 2]] for c in (0, 1)])
            X, y = X[sel], y[sel]
            A = knn_adjacency(X, min(25, max(3, n // 4)))
            v.append(float((A * (y[:, None] == y[None])).sum() / A.sum()))
        out.append(np.mean(v))
    print(ds, "same-class neighbour share at n=16,32,64:", np.round(out, 2))
