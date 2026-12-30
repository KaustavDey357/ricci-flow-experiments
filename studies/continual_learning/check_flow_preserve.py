"""Checks of the loss on UNTRAINED networks (no training)."""
import copy, sys, time, torch
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
from ricci_training import FlowMLP, edge_curvature, knn_adjacency
from flow_preserve import flow_signature, preserve_flow, soft_curvature, pdist
torch.set_num_threads(3); torch.manual_seed(0)
raw = np.frombuffer(open(sys.argv[1] + "/data/FashionMNIST/raw/train-images-idx3-ubyte", "rb").read(), np.uint8, offset=16)
X = torch.tensor(raw.reshape(-1, 784)[:256].copy()).float() / 255
k = 15
t = FlowMLP(784, 25, 8); f = t.hidden_features(X); sig = flow_signature(f, k)
print("identical network:", float(preserve_flow(f, sig, k)))
for s in (0.01, 0.05, 0.2):
    q = copy.deepcopy(t)
    with torch.no_grad():
        for p in q.hidden.parameters(): p.add_(s * p.std() * torch.randn_like(p))
    g = q.hidden_features(X); L = preserve_flow(g, sig, k)
    gr = torch.autograd.grad(L, list(q.hidden.parameters()))
    print(f"weight noise {s}: loss {float(L):.4f}  curvature only {float(preserve_flow(g, sig, k, True, False)):.4f}  lengths only {float(preserve_flow(g, sig, k, False, True)):.4f}  grad finite {all(torch.isfinite(v).all() for v in gr)} norm {float(sum((v**2).sum() for v in gr))**.5:.3f}")
# permuting the hidden units of the last layer keeps every distance, hence the whole Ricci flow
q = copy.deepcopy(t); perm = torch.randperm(25)
with torch.no_grad():
    q.hidden[-1].weight.copy_(t.hidden[-1].weight[perm]); q.hidden[-1].bias.copy_(t.hidden[-1].bias[perm])
a, b = t(X), q(X)
print("permuted last layer: flow loss", float(preserve_flow(q.hidden_features(X), sig, k)), "| correlation of old head output with before", float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
for l in (0, 2, 5, 8):
    A = knn_adjacency(f[l], k); m = A > 0
    print("layer", l, "soft vs repo curvature correlation", round(float(torch.corrcoef(torch.stack([soft_curvature(pdist(f[l]), k)[m], edge_curvature(A, "approx_orc")[m]]))[0, 1]), 3))
for n in (128, 256):
    f2 = t.hidden_features(X[:n]); s2 = flow_signature(f2, k); t0 = time.time()
    for _ in range(20): torch.autograd.grad(preserve_flow(t.hidden_features(X[:n]), s2, k), list(t.hidden.parameters()))
    print(f"batch {n}: {(time.time() - t0) / 20 * 1000:.0f} ms per step")
same = []
for h in f:
    e = torch.cdist(h.double(), h.double(), compute_mode="donot_use_mm_for_euclid_dist").fill_diagonal_(float("inf")).topk(k, 1, largest=False).indices.sort(1).values
    same.append(bool((pdist(h).fill_diagonal_(float("inf")).topk(k, 1, largest=False).indices.sort(1).values == e).all()))
print("kNN graphs identical to exact distances, per layer:", same)
