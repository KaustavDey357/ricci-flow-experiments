"""
Training neural networks by enforcing discrete Ricci flow on their feature geometry.

For consecutive layers l -> l+1 we build the k-nearest-neighbour graph G_l on the
(detached) layer-l features, compute an edge curvature kappa_l on G_l, and penalise the
mismatch between the change of Euclidean edge lengths and the discrete Ricci flow

    log d_{l+1}(e) - log d_l(e)  ~  -eta * kappa_l(e)       for every edge e of G_l,

with distances normalised by their mean over the edges of G_l (so a global rescaling
of the features is not rewarded or punished). Curvature is evaluated, not optimised: it
is the "driver" of the flow, exactly as Ric is in dg/dt = -2 Ric. Gradients only flow
through the edge lengths.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- graphs
@torch.no_grad()
def knn_adjacency(h, k):
    """Symmetric (undirected) kNN adjacency as a dense float matrix, built like the repo
    (sklearn kneighbors_graph followed by A = max(A, A^T))."""
    n = h.shape[0]
    D = torch.cdist(h, h)
    D.fill_diagonal_(float("inf"))
    idx = D.topk(k, dim=1, largest=False).indices
    A = torch.zeros(n, n, device=h.device)
    A.scatter_(1, idx, 1.0)
    return torch.maximum(A, A.T)


@torch.no_grad()
def edge_curvature(A, kind):
    """Dense edge-curvature matrix (zero off the edges), vectorised versions of
    Ricci_Curvature_Calculator.augmented_forman_ricci / approx_ollivier_ricci / forman_ricci."""
    deg = A.sum(1)
    di, dj = deg[:, None], deg[None, :]
    if kind == "forman":
        K = 4 - di - dj
    elif kind == "aug_forman":
        T = A @ A
        K = 4 - di - dj + 3 * T
    elif kind == "approx_orc":
        T = A @ A
        mx = torch.maximum(di, dj).clamp(min=1)
        mn = torch.minimum(di, dj).clamp(min=1)
        base = 1 - 1 / di.clamp(min=1) - 1 / dj.clamp(min=1)
        K = 0.5 * T / mx - 0.5 * (F.relu(base - T / mn) + F.relu(base - T / mx) - T / mx)
    else:
        raise ValueError(kind)
    return K * A


# ----------------------------------------------------------------------------- loss
def flow_loss(h_l, h_next, k, curv="approx_orc", eta=0.5, mode="flow", y=None,
              eps=1e-3, return_stats=False):
    """Discrete Ricci-flow loss for one layer transition.

    Args:
        h_l, h_next: features (n, d_l), (n, d_{l+1}); gradients flow through both.
        k: neighbours for the kNN graph on h_l.
        curv: 'approx_orc', 'aug_forman' or 'forman'.
        eta: flow step (in units of curvature standard deviations) for mode='flow'.
        mode: 'flow' -> MSE to the flow step; 'corr' -> Pearson(kappa, Delta) (minimised to -1).
        y: optional labels; if given, between-class edges get the minimum curvature of the
           graph (label-informed curvature target).
    """
    A = knn_adjacency(h_l.detach(), k)
    K = edge_curvature(A, curv)
    node_level = mode.startswith("node_")
    if node_level:
        mode = mode[5:]
        i, j = A.nonzero(as_tuple=True)  # both directions
    else:
        i, j = torch.triu(A, diagonal=1).nonzero(as_tuple=True)
    kappa = K[i, j]
    if y is not None:
        between = y[i] != y[j]
        kappa = torch.where(between, kappa.min(), kappa)

    d0 = (h_l[i] - h_l[j]).norm(dim=1)
    d1 = (h_next[i] - h_next[j]).norm(dim=1)
    d0 = d0 / (d0.mean().detach() + 1e-12)
    d1 = d1 / (d1.mean() + 1e-12)
    if node_level:
        # paper's local quantities: scalar curvature of x = mean curvature of its edges,
        # expansion of x = mean change of (normalised) distance to its graph neighbours
        n = h_l.shape[0]
        deg = A.sum(1)
        kappa = torch.zeros(n, device=h_l.device).index_add_(0, i, kappa) / deg
        delta = torch.zeros(n, device=h_l.device).index_add_(0, i, d1 - d0) / deg
    else:
        delta = torch.log(d1 + eps) - torch.log(d0 + eps)
    kappa = (kappa - kappa.mean()) / (kappa.std() + 1e-8)

    if mode == "flow":
        loss = ((delta + eta * kappa) ** 2).mean()
    elif mode == "corr":
        dc = delta - delta.mean()
        loss = (dc * kappa).mean() / (dc.std() + 1e-8)
    else:
        raise ValueError(mode)
    if return_stats:
        with torch.no_grad():
            dc = delta - delta.mean()
            corr = ((dc * kappa).mean() / (dc.std() + 1e-8)).item()
        return loss, corr
    return loss


def ricci_loss(feats, k, curv="approx_orc", eta=0.5, mode="flow", y=None, first=0):
    """Average flow loss over consecutive pairs (feats[l], feats[l+1]) of [x, h_1, ..., h_L],
    for l >= first (first > 0 restricts the term to the later layers)."""
    losses = [flow_loss(feats[l], feats[l + 1], k, curv, eta, mode, y)
              for l in range(first, len(feats) - 1)]
    return torch.stack(losses).mean()


def bridge_loss(h, y, k, curv="approx_orc", margin=2.0, use_curvature=True,
                select="all", frac=0.25):
    """Curvature-guided contrastive loss on one feature layer.

    On the kNN graph of the (detached) features, between-class edges are the 'bridges'.
    Each bridge is weighted by how negatively curved it is (standardised curvature, negative
    part), and pushed beyond `margin` x the mean edge length (squared hinge). Same-class edges
    are pulled together. Distances are divided by the mean edge length, so the loss is
    scale-free and cannot be lowered by shrinking or inflating all features.
    use_curvature=False weights every bridge equally (ablation: plain contrastive loss).
    select != "all" pushes only a fraction `frac` of the bridges, equally weighted: the most
    negatively curved ("curv"), a random subset ("random"), the shortest ("closest") or no
    bridge at all ("none", pull term only).
    """
    A = knn_adjacency(h.detach(), k)
    K = edge_curvature(A, curv)
    i, j = torch.triu(A, diagonal=1).nonzero(as_tuple=True)
    kappa = K[i, j]
    kappa = (kappa - kappa.mean()) / (kappa.std() + 1e-8)
    d = (h[i] - h[j]).norm(dim=1)
    d = d / (d.mean() + 1e-12)
    between = y[i] != y[j]
    zero = h.sum() * 0
    push = zero
    if between.any():
        w = F.relu(-kappa[between]) + 0.1  # every bridge counts a little, negative ones most
        if not use_curvature:
            w = torch.ones_like(w)
        if select != "all":
            score = {"curv": -kappa[between], "random": torch.rand_like(w), "closest": -d[between].detach(),
                     "none": torch.zeros_like(w)}[select]
            m = max(1, round(frac * len(w)))
            w = torch.zeros_like(w).index_fill_(0, score.topk(m).indices, 0.0 if select == "none" else 1.0)
        push = (w * F.relu(margin - d[between]) ** 2).sum() / w.sum().clamp(min=1e-12)
    pull = d[~between].pow(2).mean() if (~between).any() else zero
    return push + pull


# ----------------------------------------------------------------------------- model
class FlowMLP(nn.Module):
    """Same architecture as neural_networks.DNN (width x depth ReLU MLP + 1 logit), but
    exposes the hidden features as torch tensors for the flow loss."""

    def __init__(self, input_dimension=2, hidden_units=25, depth=8):
        super().__init__()
        dims = [input_dimension] + [hidden_units] * depth
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = nn.Linear(hidden_units, 1)

    def hidden_features(self, x):
        x = x.flatten(1)
        feats = [x]
        for layer in self.hidden:
            x = F.relu(layer(x))
            feats.append(x)
        return feats

    def forward(self, x):
        return self.head(self.hidden_features(x)[-1]).squeeze(-1)

    # interface used by ricci_coefficients.Ricci_Coefficients / community_structure:
    # input + hidden layers only (the 1-d output is untrained in the Ricci-only arms)
    @torch.no_grad()
    def features(self, x):
        return [f.detach().cpu().numpy() for f in self.hidden_features(x)]


class FlowCNN(nn.Module):
    """Small CNN (3 conv blocks with pooling + 2 dense layers) with the FlowMLP interface.
    Takes the flattened images from run.load (784 = 1x28x28, 3072 = CIFAR stored as HxWxC)."""

    def __init__(self, input_dimension):
        super().__init__()
        self.cifar = input_dimension == 3072
        c, side = (3, 32) if self.cifar else (1, 28)
        self.hidden = nn.ModuleList([nn.Conv2d(c, 16, 3, padding=1), nn.Conv2d(16, 32, 3, padding=1),
                                     nn.Conv2d(32, 64, 3, padding=1),
                                     nn.Linear(64 * (side // 8) ** 2, 64), nn.Linear(64, 64)])
        self.head = nn.Linear(64, 1)

    def hidden_features(self, x):
        x = x.flatten(1)
        feats = [x]
        h = x.view(-1, 32, 32, 3).permute(0, 3, 1, 2) if self.cifar else x.view(-1, 1, 28, 28)
        for layer in self.hidden:
            if isinstance(layer, nn.Conv2d):
                h = F.max_pool2d(F.relu(layer(h)), 2)
            else:
                h = F.relu(layer(h.flatten(1)))
            feats.append(h.flatten(1))
        return feats

    forward = FlowMLP.forward
    features = FlowMLP.features
