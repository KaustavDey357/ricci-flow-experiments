"""Ollivier-type curvature computed natively from attention, and the flow test built on it.

For tokens i, j with attention rows A[i], A[j] and token distances D:
    kappa(i, j) = 1 - W1(A[i], A[j]; D) / D[i, j]
"""
import numpy as np
import ot
from scipy.stats import rankdata


def pairwise_distances(H):
    """Exact float64 Euclidean distances (the float32 torch.cdist shortcut misorders near-ties)."""
    H = np.asarray(H, dtype=np.float64)
    return np.sqrt(np.maximum(((H[:, None, :] - H[None, :, :]) ** 2).sum(-1), 0.0))


def transport_cost(p, q, D):
    """W1 between two distributions over the same tokens, dropping zero-mass tokens."""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    ip, iq = np.flatnonzero(p > 0), np.flatnonzero(q > 0)
    a, b = p[ip] / p[ip].sum(), q[iq] / q[iq].sum()
    return float(ot.emd2(a, b, D[np.ix_(ip, iq)].copy(order="C")))


def pair_curvature(A, D, pairs):
    """Returns kappa and W1 for each (i, j) in pairs; A is (tokens, tokens), rows summing to 1."""
    W = np.array([transport_cost(A[i], A[j], D) for i, j in pairs])
    d = D[pairs[:, 0], pairs[:, 1]]
    return 1.0 - W / d, W


def barycentre_distance(A, H, pairs):
    """Distance between attention-averaged states: what a head does to a pair, without transport."""
    M = np.asarray(A, np.float64) @ np.asarray(H, np.float64)
    return np.linalg.norm(M[pairs[:, 0]] - M[pairs[:, 1]], axis=1)


def partial_spearman(x, y, controls=()):
    """Spearman correlation of x and y after removing the (ranked) controls linearly."""
    rx, ry = rankdata(x), rankdata(y)
    C = np.column_stack([np.ones(len(rx))] + [rankdata(c) for c in controls])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    den = np.sqrt((ex @ ex) * (ey @ ey))
    return float(ex @ ey / den) if den > 1e-12 * len(rx) else np.nan


def sample_pairs(n_tokens, n_pairs, rng, skip_first=1):
    """Distinct unordered pairs, leaving out the first token(s), which act as attention sinks."""
    i, j = np.triu_indices(n_tokens, k=1)
    keep = i >= skip_first
    i, j = i[keep], j[keep]
    pick = rng.choice(len(i), size=min(n_pairs, len(i)), replace=False)
    return np.column_stack([i[pick], j[pick]])
