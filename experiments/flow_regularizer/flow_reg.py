"""Flow-matching regularizer (Idea 8, Option A).

For every kNN link at layer l the target length at layer l+1 is one discrete Ricci flow step:
    target = old length * (1 - step * curvature)
and the loss is the gap between the real length at l+1 and that target. Lengths and targets are
divided by their mean over the links, so the overall feature scale is neither rewarded nor
punished. Graph, curvature and target carry no gradient. No labels are used.

kind = ricci   the real target
       anti    sign flipped: old length * (1 + step * curvature)
       random  the same curvature values, shuffled over the links
       keep    curvature 0: every link keeps its relative length
       shared  number of shared neighbours instead of curvature, rescaled to the curvature's mean and spread
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def knn_links(h, k):
    """Undirected kNN graph. Exact distances: cdist's default shortcut misorders near-ties."""
    d = torch.cdist(h, h, compute_mode="donot_use_mm_for_euclid_dist")
    d.fill_diagonal_(float("inf"))
    a = torch.zeros_like(d).scatter_(1, d.topk(k, largest=False).indices, 1.0)
    return torch.maximum(a, a.T)


@torch.no_grad()
def approx_ollivier(a):
    """Approximate Ollivier curvature per link, same formula as ricci_curvatures.py."""
    deg = a.sum(1)
    di, dj = deg[:, None], deg[None, :]
    t = a @ a
    mx, mn = torch.maximum(di, dj), torch.minimum(di, dj)
    base = 1 - 1 / di - 1 / dj
    return 0.5 * t / mx - 0.5 * (F.relu(base - t / mn) + F.relu(base - t / mx) - t / mx)


def step_loss(h0, h1, k, step, kind="ricci", generator=None):
    """Returns (loss, stats) for one layer transition h0 -> h1, both (batch, features)."""
    h0, h1 = h0.float(), h1.float()
    with torch.no_grad():
        a = knn_links(h0, k)
        i, j = torch.triu(a, 1).nonzero(as_tuple=True)
        kappa = approx_ollivier(a)[i, j]
        d0 = (h0[i] - h0[j]).norm(dim=1)
        used = {"ricci": kappa, "anti": -kappa, "keep": torch.zeros_like(kappa)}.get(kind)
        if kind == "shared":
            n = (a @ a)[i, j]
            used = (n - n.mean()) / n.std().clamp(min=1e-6) * kappa.std() + kappa.mean()
        if used is None:
            assert kind == "random", kind
            used = kappa[torch.randperm(len(kappa), device=kappa.device, generator=generator)]
        target = d0 * (1 - step * used).clamp(min=0.05)
        target = target / target.mean().clamp(min=1e-12)
    d1 = ((h1[i] - h1[j]).pow(2).sum(1) + 1e-12).sqrt()
    d1 = d1 / d1.mean()
    loss = (d1 - target).pow(2).mean()
    with torch.no_grad():
        stretch = torch.log(d1 / (d0 / d0.mean()).clamp(min=1e-6))
        corr = torch.corrcoef(torch.stack([stretch, kappa]))[0, 1]
    return loss, {"corr": corr, "kappa_min": kappa.min(), "kappa_max": kappa.max(), "kappa_std": kappa.std()}


def flow_loss(feats, k, step, kind="ricci", generator=None):
    """Mean over consecutive pairs of a list of features."""
    out = [step_loss(a, b, k, step, kind, generator) for a, b in zip(feats[:-1], feats[1:])]
    return torch.stack([l for l, _ in out]).mean(), [s for _, s in out]
