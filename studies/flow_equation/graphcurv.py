"""Graph curvature on a kNN graph, per node, same formulas as the paper's repo (vectorised), plus Ollivier
curvature with real distances (van der Hoorn et al.) on a subsample."""
import numpy as np
import torch


def knn(h, k):
    D = torch.cdist(h, h); D2 = D.clone(); D2.fill_diagonal_(float("inf"))
    A = torch.zeros_like(D); A.scatter_(1, D2.topk(k, dim=1, largest=False).indices, 1.0)
    return torch.maximum(A, A.T), D


def node_curvature(A, kind):
    d = A.sum(1); di, dj = d[:, None], d[None]; T = A @ A
    if kind == "aug_forman":
        K = 4 - di - dj + 3 * T
    else:
        mx, mn = torch.maximum(di, dj), torch.minimum(di, dj); base = 1 - 1 / di - 1 / dj
        K = .5 * T / mx - .5 * ((base - T / mn).clamp(min=0) + (base - T / mx).clamp(min=0) - T / mx)
    return (K * A).sum(1) / d


def hop_distances(A, need):
    """Hop counts by breadth-first search, stopped once every pair in `need` is reached (inf if unreachable)."""
    A = A.float(); D = torch.full_like(A, float("inf")); D.fill_diagonal_(0); reach = torch.eye(len(A), dtype=torch.float32); d = 0
    while bool(torch.isinf(D[need]).any()):
        d += 1
        new = ((reach @ A) > 0) & torch.isinf(D)
        if not new.any():
            break
        D[new] = d; reach = new.float()
    return D.double()


def ball_ollivier(D, eps, nodes, rng, per_node=6):
    """Mean Ollivier curvature 1 - W1(ball_x, ball_y) / d(x, y) over a few neighbours y at distance about eps,
    with uniform measures on eps-balls and straight-line distances as the cost."""
    import ot
    D = D.numpy(); out = np.full(len(nodes), np.nan)
    for a, x in enumerate(nodes):
        cand = np.where((D[x] > .7 * eps) & (D[x] < 1.3 * eps))[0]
        if not len(cand):
            continue
        Bx = np.where(D[x] < eps)[0]; v = []
        for y in rng.choice(cand, min(per_node, len(cand)), replace=False):
            By = np.where(D[y] < eps)[0]
            W = ot.emd2(np.full(len(Bx), 1 / len(Bx)), np.full(len(By), 1 / len(By)), D[np.ix_(Bx, By)])
            v.append(1 - W / D[x, y])
        out[a] = np.mean(v)
    return out


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(np.asarray(a)[ok], np.asarray(b)[ok]).statistic)
