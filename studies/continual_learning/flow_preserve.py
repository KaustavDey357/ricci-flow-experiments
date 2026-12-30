"""Ricci-flow preservation loss for continual learning.

Before task k starts, a frozen copy of the network (the teacher) holds everything learned so far.
For a batch of probe inputs and every layer step l -> l+1 the teacher's Ricci flow is described by
    kappa_l(e)  curvature of edge e of the k-nearest-neighbour graph of the layer-l features
    delta_l(e)  log change of that edge's (mean-normalised) length from layer l to l+1
which are the two sides of the discrete flow equation delta = -eta * kappa. While task k is learned,
the student has to keep both, on the teacher's edges. The loss is zero when the student equals the
teacher, so it only acts once the network drifts.

kNN graphs are not differentiable, so the curvature term uses a soft adjacency: a sigmoid of
(k-th-neighbour radius - distance). Teacher and student use the same soft formula.
"""
import torch
import torch.nn.functional as F

EPS = 1e-6


def pdist(h):
    """Pairwise distances divided by their mean. In float64: the same formula in float32 misorders
    near-ties in the kNN graphs."""
    h = h.double()
    h = h - h.mean(0)
    sq = (h ** 2).sum(1)
    d = torch.sqrt((sq[:, None] + sq[None, :] - 2 * h @ h.T).clamp(min=0) + EPS ** 2)
    return d / d.mean().clamp(min=EPS)


def soft_curvature(d, k, tau=0.03):
    """Approximate Ollivier curvature (Tian et al. 2023, as in ricci_curvatures.py) with soft edges.
    tau is relative to each edge's k-th-neighbour radius, so it adapts to dense and sparse regions."""
    n = d.shape[0]
    off = 1 - torch.eye(n, device=d.device)
    r = d.detach().topk(k + 1, dim=1, largest=False).values[:, -1]
    R = torch.maximum(r[:, None], r[None, :]).clamp(min=1e-3)
    A = torch.sigmoid((1 - d / R) / tau) * off
    deg, T = A.sum(1).clamp(min=1), A @ A
    mx, mn = torch.maximum(deg[:, None], deg[None, :]), torch.minimum(deg[:, None], deg[None, :])
    base = 1 - 1 / deg[:, None] - 1 / deg[None, :]
    return T / mx - 0.5 * (F.relu(base - T / mn) + F.relu(base - T / mx))


def flow_signature(feats, k):
    """Teacher side: edges, curvature and edge-length change for every layer step (no gradient)."""
    with torch.no_grad():
        D = [pdist(h) for h in feats]
        out = []
        for d0, d1 in zip(D[:-1], D[1:]):
            idx = d0.clone().fill_diagonal_(float("inf")).topk(k, dim=1, largest=False).indices
            A = torch.zeros_like(d0).scatter_(1, idx, 1.0)
            i, j = torch.triu(torch.maximum(A, A.T), 1).nonzero(as_tuple=True)
            out.append((i, j, soft_curvature(d0, k)[i, j], torch.log(d1[i, j]) - torch.log(d0[i, j])))
        return out


def preserve_flow(feats, signature, k, use_curvature=True, use_expansion=True):
    """Student side: squared change of curvature and of edge expansion, each in units of the
    teacher's own variance, averaged over layer steps. use_curvature=False is the ablation that keeps
    only edge lengths (local distance distillation, no curvature)."""
    D = [pdist(h) for h in feats]
    total = feats[-1].sum() * 0
    for (d0, d1), (i, j, kappa, delta) in zip(zip(D[:-1], D[1:]), signature):
        if use_curvature:
            total = total + F.mse_loss(soft_curvature(d0, k)[i, j], kappa) / (kappa.var() + 1e-4)
        if use_expansion:
            total = total + F.mse_loss(torch.log(d1[i, j]) - torch.log(d0[i, j]), delta) / (delta.var() + 1e-4)
    return total / len(signature)
