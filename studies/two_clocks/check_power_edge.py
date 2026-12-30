"""Positive control: move untrained features by an artificial curvature-driven step and see whether flow_test notices."""
import sys, os, numpy as np, pandas as pd, torch
import common as C
from flow_test import *
torch.set_num_threads(2)
X, y = C.load_train(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")); _, _, p = C.split_indices(y)
x = torch.tensor(X[p] / 255., dtype=torch.float32); x = (x - x.mean((0, 2, 3), keepdim=True)) / x.std((0, 2, 3), keepdim=True)
def move(h, kind, eps, k, seed=0):
    A = knn_graph(h, k); K = curvature(A, "approx_orc")
    if kind == "curvature flow": W = K / K.abs().max()
    if kind == "anti flow": W = -K / K.abs().max()
    if kind == "plain smoothing": W = A
    if kind == "shuffled curvature":
        i, j = torch.where(torch.triu(A) > 0); v = K[i, j][torch.randperm(len(i), generator=torch.Generator().manual_seed(seed))]
        W = torch.zeros_like(K); W[i, j] = v; W[j, i] = v; W = W / K.abs().max()
    return h + eps * (W @ h - W.sum(1, keepdim=True) * h) / A.sum(1, keepdim=True)
rows = []
for arch in ("resnet", "vit"):
    for seed in range(3):
        torch.manual_seed(seed); net = C.make_net(arch).eval()
        with torch.no_grad(): h = torch.cat([net.layers(b)[-1] for b in x.split(250)])
        for kind in ("curvature flow", "anti flow", "shuffled curvature", "plain smoothing"):
            for eps in (0.3, 1.0):
                rows.append(dict(arch=arch, seed=seed, kind=kind, eps=eps, **edge_test(h, move(h, kind, eps, 50), 50)))
d = pd.DataFrame(rows); d.to_csv("ml_pipeline/power_check_edge.csv", index=False)
pd.set_option("display.width", 200)
g = d.groupby(["kind", "arch", "eps"])
print(g[["kept", "edge", "edge_null", "edge_null_sd", "edge_excess", "edge_rev", "edge_excess_rev"]].mean().round(3).to_string())
print(g["edge_excess"].agg(["min", "max"]).round(3).to_string())
