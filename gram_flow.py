"""step_test and the curvature summaries of flow_metrics.py, computed from n x n Gram matrices instead of features.
Every cloud the test needs (noisy, smoothed) is a linear mix of the original points, so the Gram matrix is enough
and 160x32x32 feature maps never have to be held for two layers at once."""
import torch
from flow_metrics import coefficient, edge_curvature, hop_distances, neighbour_overlap, node_curvature, pearson


@torch.no_grad()
def gram(h):
    """Centred Gram matrix in float64."""
    n = len(h); h = h.flatten(1); m = h.mean(0, keepdim=True)
    G = torch.zeros(n, n, dtype=torch.float64)
    for p, q in zip(h.split(16384, 1), m.split(16384, 1)):
        p = (p - q).double(); G += p @ p.T
    return G


def dist2(G):
    d = G.diagonal()
    return (d[:, None] + d[None] - 2 * G).clamp_(min=0)


def graph(G, k):
    D = dist2(G); D.fill_diagonal_(float("inf"))
    A = torch.zeros(len(G), len(G))
    A.scatter_(1, D.topk(k, 1, largest=False).indices, 1.0)
    return torch.maximum(A, A.T)


def noise_parts(G, seed):
    n = len(G); R = torch.randn(n, n, generator=torch.Generator().manual_seed(seed)).double() / n ** 0.5
    NG = R @ G                                  # G is centred, so R @ C @ h has Gram R G R^T
    return NG + NG.T, NG @ R.T


def matched(G, A, target, k, seed, steps=10):
    P, Q = noise_parts(G, seed); lo, hi = -14.0, 4.0
    for _ in range(steps):
        s = 2.0 ** ((lo + hi) / 2); out = G + s * P + s * s * Q
        lo, hi = ((lo + hi) / 2, hi) if neighbour_overlap(A, graph(out, k)) > target else (lo, (lo + hi) / 2)
    return out


def smoothed(G, A, eps):
    W = (1 - eps) * torch.eye(len(G), dtype=torch.float64) + eps * (A / A.sum(1, keepdim=True)).double()
    return W @ G @ W.T


def link_coefs(Ga, Gb, A, K, eps=(0.05, 0.3)):
    """As in flow_metrics, but two smoothing strengths are partialled out: with one, smoothing of another strength
    scored up to +-0.5 (check_smooth.py); with two it stays within about +-0.2 and planted flow still scores -0.5 to -0.75."""
    i, j = torch.where(torch.triu(A) > 0)
    ll = lambda G: 0.5 * torch.log(dist2(G)[i, j] + 1e-24)
    la, dl, k = ll(Ga), ll(Gb) - ll(Ga), K[i, j].double()
    one, out = torch.ones_like(la), {}
    for name, cov in (("link", [one, la]), ("beyond", [one, la, la ** 2, *(ll(smoothed(Ga, A, e)) - la for e in eps)])):
        M = torch.stack(cov, 1); res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
        rk, rd = res(k), res(dl); out[name] = pearson(rk, rd)
    # MAIN MEASURE (fix from the Idea 1 study): curvature's unique share of the WHOLE length change (semi-partial), so
    # that tiny leftovers of pure smoothing stay near zero instead of looking like strong flow.
    out["unique"] = float((rk * rd).sum() / (rk.norm() * (dl - dl.mean()).norm()))
    return out


@torch.no_grad()
def step(Ga, Gb, k, draws=3, kind="approx_orc", y=None, null=True):
    A, B = graph(Ga, k), graph(Gb, k); K = edge_curvature(A, kind); c = node_curvature(A, kind)
    kept = neighbour_overlap(A, B)
    full = lambda G, P: {"hop": coefficient(A, c, hop_distances(P))[0], **link_coefs(Ga, G, A, K)}
    real = full(Gb, B); e = K[torch.triu(A) > 0]
    r = dict(kept=kept, curv_mean=float(c.mean()), curv_sd=float(c.std()), edge_curv_sd=float(e.std()), **real)
    if y is not None:
        r["purity"] = float((A * (y[:, None] == y[None])).sum() / A.sum())
    if null:
        nl = [full(G, graph(G, k)) for G in (matched(Ga, A, kept, k, s) for s in range(draws))]
        for m in real:
            v = torch.tensor([q[m] for q in nl]); r |= {m + "_null": float(v.mean()), m + "_excess": real[m] - float(v.mean())}
    return r
