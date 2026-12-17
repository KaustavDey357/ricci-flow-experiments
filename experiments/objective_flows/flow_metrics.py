"""Layer Ricci coefficients with the paper's definition (ricci_coefficients.Ricci_Coefficients
.layer_ricci_coefficient), vectorised, plus the chance-level controls Idea 1 needs.

A "cloud" is an (n, d) float tensor: the features of the same n images at one layer."""
import torch


@torch.no_grad()
def sq_dists(h):
    """Squared Euclidean distances in float64 (float32 misorders near-ties in the kNN graph)."""
    n = len(h)
    G = torch.zeros(n, n, dtype=torch.float64, device=h.device)
    h = h - h.mean(0, keepdim=True)
    for part in h.split(8192, dim=1):
        p = part.double()
        G += p @ p.T
    d = G.diagonal()
    D = (d[:, None] + d[None, :] - 2 * G).clamp_(min=0)
    D.fill_diagonal_(float("inf"))
    return D


@torch.no_grad()
def knn_graph(h, k, D=None):
    D = sq_dists(h) if D is None else D
    idx = D.topk(k, dim=1, largest=False).indices
    A = torch.zeros(len(D), len(D), device=D.device)
    A.scatter_(1, idx, 1.0)
    return torch.maximum(A, A.T)


@torch.no_grad()
def hop_distances(A):
    """Unweighted shortest paths; inf where unreachable."""
    n = len(A)
    D = torch.full((n, n), float("inf"), device=A.device)
    D.fill_diagonal_(0)
    reach, d = torch.eye(n, device=A.device), 0
    while True:
        d += 1
        new = ((reach @ A) > 0) & torch.isinf(D)
        if not new.any():
            return D
        D[new] = d
        reach = new.float()


@torch.no_grad()
def edge_curvature(A, kind="approx_orc"):
    deg = A.sum(1)
    di, dj = deg[:, None], deg[None, :]
    T = A @ A
    if kind == "aug_forman":
        return (4 - di - dj + 3 * T) * A
    mx, mn = torch.maximum(di, dj), torch.minimum(di, dj)
    base = 1 - 1 / di - 1 / dj
    K = 0.5 * T / mx - 0.5 * ((base - T / mn).clamp(min=0) + (base - T / mx).clamp(min=0) - T / mx)
    return K * A


def node_curvature(A, kind="approx_orc"):
    return edge_curvature(A, kind).sum(1) / A.sum(1)


def pearson(a, b):
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    den = float(torch.sqrt((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum()) / den if den > 1e-12 else float("nan")


@torch.no_grad()
def expansion(A, hops_next):
    """Mean change in hop distance from each node to its neighbours (they sit at distance 1 now)."""
    return torch.where(A > 0, hops_next, torch.zeros((), device=A.device)).sum(1) / A.sum(1) - 1


@torch.no_grad()
def coefficient(A, curv, hops_next):
    """Returns (Pearson coefficient, share of nodes whose neighbourhood stays connected)."""
    eta = expansion(A, hops_next)
    ok = torch.isfinite(eta)
    return (pearson(curv[ok], eta[ok]) if ok.sum() > 2 else float("nan")), float(ok.float().mean())


def neighbour_overlap(A, B):
    """Share of layer-l links that are still links in the next layer."""
    return float((A * B).sum() / A.sum())


@torch.no_grad()
def jitter_null(h, k, target_overlap, seed=0, steps=12):
    """A cloud with NO learned flow: the same points plus isotropic noise, with the noise size chosen so
    that as many neighbours survive as in the real next layer. Noise is added to the squared-distance
    geometry through a random projection, so it stays cheap for wide layers."""
    g = torch.Generator(device=h.device).manual_seed(seed)
    if h.shape[1] > 1024:
        P = torch.randn(h.shape[1], 1024, generator=g, device=h.device) / 1024 ** 0.5
        h = h @ P
    A = knn_graph(h, k)
    noise = torch.randn(h.shape, generator=g, device=h.device) * h.std()
    lo, hi = -10.0, 6.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        B = knn_graph(h + 2.0 ** mid * noise, k)
        lo, hi = (mid, hi) if neighbour_overlap(A, B) > target_overlap else (lo, mid)
    return A, B


# ---------- link-length test (form proposed by the Idea 5 study, two_clocks/flow_test.py)
@torch.no_grad()
def shaped_noise(h, seed):
    """Noise with the cloud's own covariance, so it stays inside the directions the features use."""
    g = torch.Generator(device=h.device).manual_seed(seed)
    c = h - h.mean(0)
    return (torch.randn(len(h), len(h), generator=g, device=h.device) @ c) / len(h) ** 0.5


@torch.no_grad()
def matched_noise(h, A, target, k, seed, steps=10):
    """h plus shaped noise, sized so that the share of surviving neighbours equals target."""
    z, lo, hi = shaped_noise(h, seed), -14.0, 4.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        out = h + 2.0 ** mid * z
        lo, hi = (mid, hi) if neighbour_overlap(A, knn_graph(out, k)) > target else (lo, mid)
    return out


def smooth(h, A, eps):
    """One plain diffusion step: every point moves towards the mean of its neighbours, curvature ignored."""
    return h + eps * (A @ h / A.sum(1, keepdim=True) - h)


@torch.no_grad()
def link_coefs(a, b, A):
    """Correlation over links between curvature and log length change. Ricci flow predicts negative.
    'link': current length partialled out. 'beyond': also the change plain smoothing would cause."""
    i, j = torch.where(torch.triu(A) > 0)
    ll = lambda h: torch.log(sq_dists(h)[i, j].sqrt() + 1e-12)     # no per-link copies of wide features
    la, dl, K = ll(a), ll(b) - ll(a), edge_curvature(A)[i, j].double()
    one, out = torch.ones_like(la), {}
    for name, cov in (("link", [one, la]), ("beyond", [one, la, la ** 2, ll(smooth(a, A, 0.3)) - la])):
        M = torch.stack(cov, 1)
        res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
        out[name] = pearson(res(K), res(dl))
    # MAIN MEASURE. Two smoothing strengths removed, and scored against the WHOLE length change (semi-partial), so
    # tiny leftovers of pure smoothing stay near zero instead of looking like strong flow (02c_smoothing_check.py).
    M = torch.stack([one, la, la ** 2] + [ll(smooth(a, A, e)) - la for e in (0.05, 0.3)], 1)
    res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
    rk, rd, full = res(K), res(dl), (dl - dl.mean()).norm()
    out["unique"] = float((rk * rd).sum() / (rk.norm() * full)) if float(full) > 1e-12 else float("nan")
    return out


@torch.no_grad()
def step_test(a, b, k, draws=3):
    """All three measures for the step a -> b: raw value, matched-noise value and their difference."""
    A, B = knn_graph(a, k), knn_graph(b, k)
    curv, kept = node_curvature(A), neighbour_overlap(A, B)
    full = lambda p, P: {"hop": coefficient(A, curv, hop_distances(P))[0], **link_coefs(a, p, A)}
    real, null = full(b, B), []
    for s in range(draws):
        n = matched_noise(a, A, kept, k, s)
        null.append(full(n, knn_graph(n, k)))
    r = {"kept": kept}
    for m in real:
        v = torch.tensor([q[m] for q in null])
        r |= {m: real[m], m + "_null": float(v.mean()), m + "_null_sd": float(v.std()), m + "_excess": real[m] - float(v.mean())}
    return r
