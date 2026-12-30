"""Which 'more than smoothing' test is silent for smoothing and class contraction but still sees a curvature-driven step?"""
import os, numpy as np, pandas as pd, torch, common as C
from flow_test import *


def specific(a, b, A, y):
    """The test first planned (length, local density and same-class link partialled out). Rejected: it calls plain smoothing a flow."""
    i, j = torch.where(torch.triu(A) > 0); a, b = a.double(), b.double()
    la = torch.log((a[i] - a[j]).norm(dim=1) + 1e-12); lb = torch.log((b[i] - b[j]).norm(dim=1) + 1e-12)
    m = torch.zeros(len(a), dtype=torch.double).index_add_(0, i, la).index_add_(0, j, la) / A.sum(1)
    lo, hi = torch.minimum(m[i], m[j]), torch.maximum(m[i], m[j]); K = curvature(A, "approx_orc")[i, j].double()
    M = torch.stack([torch.ones_like(la), la, lo, hi, (y[i] == y[j]).double()], 1)
    res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
    return pearson(res(K), res(lb - la))


X, y = C.load_train(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")); _, _, p = C.split_indices(y); yp = torch.tensor(y[p])
x = torch.tensor(X[p] / 255., dtype=torch.float32); x = (x - x.mean((0, 2, 3), keepdim=True)) / x.std((0, 2, 3), keepdim=True)
def move(h, kind, eps, k):
    A = knn_graph(h, k); K = curvature(A, "approx_orc"); deg = A.sum(1, keepdim=True)
    if kind == "class contraction": return h + eps * .5 * (torch.stack([h[yp == c].mean(0) for c in range(10)])[yp] - h)
    if kind == "smoothing": W = A
    if kind == "smoothing + noise": h = jitter(h, .05, 7); W = A
    if kind == "curvature flow": W = K / K.abs().max()
    if kind == "anti flow": W = -K / K.abs().max()
    if kind == "smoothing + curvature": W = A + K / K.abs().max()
    return h + eps * (W @ h - W.sum(1, keepdim=True) * h) / deg
rows = []
for arch in ("resnet", "plain", "vit"):
    for seed in range(3):
        torch.manual_seed(seed); net = C.make_net(arch).eval()
        with torch.no_grad(): h = torch.cat([net.layers(b)[-1] for b in x.split(250)])
        for kind in ("curvature flow", "anti flow", "smoothing + curvature", "smoothing", "smoothing + noise", "class contraction"):
            for eps in (.3, 1.):
                b = move(h, kind, eps, 50); rows.append(dict(arch=arch, seed=seed, kind=kind, eps=eps, specific=specific(h, b, knn_graph(h, 50), yp), **beyond_test(h, b, 50, yp)))
d = pd.DataFrame(rows); d.to_csv("ml_pipeline/specific_check.csv", index=False)
print(d.groupby(["kind", "eps", "arch"])[["specific", "beyond_excess", "beyond_class_excess"]].mean().round(2).unstack("arch").to_string())
print(d.groupby(["kind", "eps"])[["specific", "beyond_excess", "beyond_class_excess"]].agg(["min", "max"]).round(2).to_string())
