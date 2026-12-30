"""Fast layer Ricci coefficients, same definition as ricci_coefficients.Ricci_Coefficients
.layer_ricci_coefficient in the paper's repo, but vectorised so it can run after every task."""
import numpy as np
import torch


@torch.no_grad()
def knn_graph(h, k):
    h = h.double()  # exact distances: the fast float32 formula misorders near-ties
    D = torch.cdist(h, h, compute_mode="donot_use_mm_for_euclid_dist")
    D.fill_diagonal_(float("inf"))
    idx = D.topk(k, dim=1, largest=False).indices
    A = torch.zeros(len(h), len(h))
    A.scatter_(1, idx, 1.0)
    return torch.maximum(A, A.T)


@torch.no_grad()
def hop_distances(A, need=None):
    """Unweighted shortest paths by breadth-first matrix products; inf if unreachable.
    need: boolean mask of the pairs that matter; the search stops once all of them are found."""
    n = len(A)
    D = torch.full((n, n), float("inf"))
    D.fill_diagonal_(0)
    reach = torch.eye(n)
    d = 0
    while need is None or bool(torch.isinf(D[need]).any()):
        d += 1
        new = ((reach @ A) > 0) & torch.isinf(D)
        if not new.any():
            return D
        D[new] = d
        reach = new.float()
    return D


@torch.no_grad()
def curvature(A, kind):
    deg = A.sum(1)
    di, dj = deg[:, None], deg[None, :]
    T = A @ A
    if kind == "aug_forman":
        K = 4 - di - dj + 3 * T
    elif kind == "approx_orc":
        mx, mn = torch.maximum(di, dj), torch.minimum(di, dj)
        base = 1 - 1 / di - 1 / dj
        K = 0.5 * T / mx - 0.5 * ((base - T / mn).clamp(min=0) + (base - T / mx).clamp(min=0) - T / mx)
    else:
        raise ValueError(kind)
    return K * A


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = float(torch.sqrt((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum()) / den if den > 1e-12 else float("nan")


@torch.no_grad()
def flow_profile(feats, k, kinds=("approx_orc", "aug_forman"), y=None):
    """feats: list of (n, d) float tensors (input, hidden 1, ...). Returns per-layer summaries."""
    graphs = [knn_graph(torch.as_tensor(f).float(), k) for f in feats]
    dists = [hop_distances(A) for A in graphs]
    out = {"nodes_used": [], "mean_eta": [], "same_class_edges": []}
    for kd in kinds:
        out[f"coef_{kd}"], out[f"mean_curv_{kd}"] = [], []
    scal = {kd: [] for kd in kinds}
    for l, A in enumerate(graphs):
        deg = A.sum(1)
        for kd in kinds:
            s = curvature(A, kd).sum(1) / deg
            scal[kd].append(s)
            out[f"mean_curv_{kd}"].append(float(s.mean()))
        if y is not None:
            same = (y[:, None] == y[None, :]).float()
            out["same_class_edges"].append(float((A * same).sum() / A.sum()))
        if l == len(graphs) - 1:
            break
        nxt = torch.where(A > 0, dists[l + 1], torch.zeros(()))
        eta = nxt.sum(1) / deg - 1          # neighbours sit at hop distance 1 in layer l
        ok = torch.isfinite(eta)            # the paper skips nodes whose neighbourhood disconnects
        out["nodes_used"].append(float(ok.float().mean()))
        out["mean_eta"].append(float(eta[ok].mean()) if ok.any() else float("nan"))
        for kd in kinds:
            out[f"coef_{kd}"].append(pearson(scal[kd][l][ok], eta[ok]) if ok.sum() > 2 else float("nan"))
    return out
