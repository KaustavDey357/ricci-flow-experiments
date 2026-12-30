"""Explicit discrete Ricci-flow step for batched point clouds.

One step asks every kNN edge to change length by d -> d * (1 - eta * kappa).
Points are moved by the symmetric update that does this to first order for an
isolated edge, averaged over a point's neighbours:
    x_i <- x_i + eta * mean_j w_ij (x_j - x_i),   w_ij = kappa_ij for the Ricci arm.
Controls only change w_ij, so every arm has the same cost path and parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = ("none", "ricci", "uniform", "shuffled", "flipped", "random")


def knn_adjacency(x, k):
    """Symmetrised kNN adjacency (B,N,N), no self loops."""
    d = torch.cdist(x, x)
    d.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    idx = d.topk(k, largest=False).indices
    A = torch.zeros_like(d).scatter_(2, idx, 1.0)
    return torch.maximum(A, A.transpose(1, 2))


def approx_orc(A):
    """Approximate Ollivier-Ricci curvature (same formula as the repo), zero off edges."""
    deg = A.sum(-1)
    di, dj = deg[:, :, None], deg[:, None, :]
    mx, mn = torch.maximum(di, dj).clamp(min=1), torch.minimum(di, dj).clamp(min=1)
    tri = A @ A
    base = 1 - 1 / di.clamp(min=1) - 1 / dj.clamp(min=1)
    k = 0.5 * tri / mx - 0.5 * ((base - tri / mn).clamp(min=0) + (base - tri / mx).clamp(min=0) - tri / mx)
    return k * A


def _shuffle_edges(K, A, gen=None):
    """Permute curvature values among the edges of each cloud, keeping symmetry."""
    out = torch.zeros_like(K)
    for b in range(K.shape[0]):
        i, j = torch.triu(A[b], 1).nonzero(as_tuple=True)
        v = K[b, i, j][torch.randperm(len(i), generator=gen).to(i.device)]
        out[b, i, j] = v
        out[b, j, i] = v
    return out


@torch.no_grad()
def edge_weights(x, k, arm):
    """Detached edge weights (B,N,N) and degrees. All arms share the mean |w| of the Ricci arm."""
    A = knn_adjacency(x, k)
    deg = A.sum(-1, keepdim=True).clamp(min=1)
    K = approx_orc(A)
    if arm == "ricci":
        W = K
    elif arm == "flipped":
        W = -K
    elif arm == "uniform":
        W = A * (K.abs().sum((1, 2), keepdim=True) / A.sum((1, 2), keepdim=True))
    elif arm == "shuffled":
        W = _shuffle_edges(K, A)
    else:
        raise ValueError(arm)
    return W / deg, K, A


def flow_displacement(h, W):
    """mean_j w_ij (h_j - h_i) for features h (B,N,C)."""
    return W @ h - W.sum(-1, keepdim=True) * h


class FlowLayer(nn.Module):
    """One flow step. eta = softplus(raw) is learned and always positive, so a
    sign-flipped arm cannot learn its way back to the Ricci arm."""

    def __init__(self, arm="ricci", k=16, eta0=0.5):
        super().__init__()
        assert arm in ARMS
        self.arm, self.k = arm, k
        self.raw = nn.Parameter(torch.tensor(float(eta0)).expm1().log())

    @property
    def eta(self):
        return F.softplus(self.raw)

    def forward(self, xyz, h=None):
        h = xyz if h is None else h
        if self.arm == "none":
            return h
        if self.arm == "random":
            W, _, _ = edge_weights(xyz, self.k, "ricci")
            size = flow_displacement(h, W).norm(dim=-1, keepdim=True)
            return h + self.eta * size * F.normalize(torch.randn_like(h), dim=-1)
        W, _, _ = edge_weights(xyz, self.k, self.arm)
        return h + self.eta * flow_displacement(h, W)
