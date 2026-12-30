"""Is a change between two point clouds Ricci-flow-like beyond what structureless noise gives?"""
import numpy as np
import torch
from ricci_metrics import knn_graph, hop_distances, curvature, pearson


def coef(A, B):
    """Ricci coefficient for graph A -> graph B (paper definition, approx-Ollivier)."""
    deg = A.sum(1)
    eta = torch.where(A > 0, hop_distances(B, need=A > 0), torch.zeros(())).sum(1) / deg - 1
    ok = torch.isfinite(eta); s = curvature(A, "approx_orc").sum(1) / deg
    return pearson(s[ok], eta[ok])


def kept(A, B):
    return float((A * B).sum() / A.sum())


def jitter(h, size, seed):
    """Noise with the cloud's own covariance."""
    g = torch.Generator().manual_seed(seed); c = h - h.mean(0)
    return h + size * (torch.randn(len(h), len(h), generator=g) @ c) / np.sqrt(len(h))


def matched_noise_graph(h, A, target, k, seed, steps=9):
    """Graph of jittered h whose share of kept neighbours equals target (bisection on log noise size)."""
    lo, hi = -4.0, 1.0
    for _ in range(steps):
        mid = (lo + hi) / 2; B = knn_graph(jitter(h, 10 ** mid, seed), k)
        lo, hi = (mid, hi) if kept(A, B) > target else (lo, mid)
    return B


def flow_test(a, b, k, draws=3):
    """Forward coefficient minus its noise-matched null, the same backwards, and forward minus backward."""
    A, B = knn_graph(a, k), knn_graph(b, k); sh = kept(A, B)
    f, r = coef(A, B), coef(B, A)
    nf = [coef(A, matched_noise_graph(a, A, sh, k, s)) for s in range(draws)]
    nr = [coef(B, matched_noise_graph(b, B, kept(B, A), k, s)) for s in range(draws)]
    return dict(fwd=f, rev=r, kept=sh, null_fwd=np.mean(nf), null_sd=np.std(nf, ddof=1), excess=f - np.mean(nf),
                excess_rev=r - np.mean(nr))


def edge_coef(a, b, A):
    """Direct version: over the links of graph A, does higher curvature mean the link gets shorter (log length ratio)?
    Ricci flow predicts a negative value. Current link length is partialled out, because short links lengthen under any noise."""
    i, j = torch.where(torch.triu(A) > 0)
    a, b = a.double(), b.double()
    la = torch.log((a[i] - a[j]).norm(dim=1) + 1e-12); lb = torch.log((b[i] - b[j]).norm(dim=1) + 1e-12)
    K = curvature(A, "approx_orc")[i, j].double(); M = torch.stack([torch.ones_like(la), la], 1)
    res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
    return pearson(res(K), res(lb - la))


def edge_test(a, b, k, draws=3, steps=9):
    A, B = knn_graph(a, k), knn_graph(b, k); sh = kept(A, B); out = {}
    for name, p, q, P, Q in (("", a, b, A, B), ("_rev", b, a, B, A)):
        null = []
        for s in range(draws):
            lo, hi = -4.0, 1.0
            for _ in range(steps):
                mid = (lo + hi) / 2; z = jitter(p, 10 ** mid, s)
                lo, hi = (mid, hi) if kept(P, knn_graph(z, k)) > kept(P, Q) else (lo, mid)
            null.append(edge_coef(p, z, P))
        c = edge_coef(p, q, P)
        out |= {"edge" + name: c, "edge_null" + name: np.mean(null), "edge_null_sd" + name: np.std(null, ddof=1), "edge_excess" + name: c - np.mean(null)}
    return dict(kept=sh, **out)


def beyond_coef(a, b, A, y=None):
    """edge_coef with more partialled out: squared length, the change one plain-smoothing step would cause (same idea as
    objective_flows/flow_metrics.link_coefs 'beyond') and, if labels are given, whether the link joins two images of one class."""
    i, j = torch.where(torch.triu(A) > 0); a, b = a.double(), b.double(); D = A.double()
    ll = lambda h: torch.log((h[i] - h[j]).norm(dim=1) + 1e-12)
    la = ll(a); sm = ll(a + 0.3 * (D @ a / D.sum(1, keepdim=True) - a)) - la
    cols = [torch.ones_like(la), la, la ** 2, sm] + ([] if y is None else [(y[i] == y[j]).double()])
    M = torch.stack(cols, 1); res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
    return pearson(res(curvature(A, "approx_orc")[i, j].double()), res(ll(b) - la))


def matched_noise_points(h, A, target, k, seed, steps=9):
    lo, hi = -4.0, 1.0
    for _ in range(steps):
        mid = (lo + hi) / 2; z = jitter(h, 10 ** mid, seed)
        lo, hi = (mid, hi) if kept(A, knn_graph(z, k)) > target else (lo, mid)
    return z


def beyond_test(a, b, k, y, draws=3):
    A, B = knn_graph(a, k), knn_graph(b, k); N = [matched_noise_points(a, A, kept(A, B), k, s) for s in range(draws)]
    out = {}
    for n, yy in (("beyond", None), ("beyond_class", y)):
        null = [beyond_coef(a, z, A, yy) for z in N]; c = beyond_coef(a, b, A, yy)
        out |= {n: c, n + "_null": np.mean(null), n + "_excess": c - np.mean(null)}
    return out
