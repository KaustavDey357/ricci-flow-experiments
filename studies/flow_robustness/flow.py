"""Flow measurements for one network on one fixed image set. Curvature, graph and null code: flow_metrics.py
(copied from the Idea 1 study, objective_flows)."""
import numpy as np
import torch
from flow_metrics import coefficient, hop_distances, jitter_null, knn_graph, neighbour_overlap, node_curvature


@torch.no_grad()
def profile(feats, k, kind="approx_orc", null_seed=None, y=None):
    """feats: per-layer (n, d) tensors, input first. One dict per layer step."""
    graphs = [knn_graph(f, k) for f in feats]
    hops = [None] + [hop_distances(A) for A in graphs[1:]]
    rows = []
    for l in range(len(feats) - 1):
        c = node_curvature(graphs[l], kind)
        coef, used = coefficient(graphs[l], c, hops[l + 1])
        ov = neighbour_overlap(graphs[l], graphs[l + 1])
        r = dict(layer=l + 1, coef=coef, used=used, overlap=ov, curv_mean=float(c.mean()), curv_sd=float(c.std()))
        if y is not None:
            r["purity"] = float((graphs[l] * (y[:, None] == y[None, :])).sum() / graphs[l].sum())
        if null_seed is not None:
            A, B = jitter_null(feats[l], k, ov, seed=null_seed)
            r["null"] = coefficient(A, node_curvature(A, kind), hop_distances(B))[0]
            r["excess"] = coef - r["null"]
        rows.append(r)
    return rows


@torch.no_grad()
def pair_coefficient(a, b, k, kind="approx_orc"):
    """Coefficient between any two layers; used for the shuffled-layer control."""
    A = knn_graph(a, k)
    return coefficient(A, node_curvature(A, kind), hop_distances(knn_graph(b, k)))[0]
