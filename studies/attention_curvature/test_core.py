"""Checks on invented data with known answers. No pretrained model needed."""
import time
import numpy as np
from scipy.optimize import linprog
from attention_curvature import *

rng = np.random.default_rng(0)
n = 12
H = rng.normal(size=(n, 5)); D = pairwise_distances(H); P = sample_pairs(n, 30, rng)

# 1. identical rows: no transport, curvature 1
k, _ = pair_curvature(np.full((n, n), 1 / n), D, P); assert np.allclose(k, 1)
# 2. each token attends only to itself: cost equals distance, curvature 0
k, _ = pair_curvature(np.eye(n), D, P); assert np.allclose(k, 0, atol=1e-9)
# 3. agrees with a generic linear-programming solver
A = rng.dirichlet(np.full(n, .4), size=n)
for i, j in P[:8]:
    Aeq = np.vstack([np.kron(np.eye(n), np.ones(n)), np.kron(np.ones(n), np.eye(n))])
    r = linprog(D.ravel(), A_eq=Aeq, b_eq=np.r_[A[i], A[j]], method="highs")
    assert abs(r.fun - transport_cost(A[i], A[j], D)) < 1e-8
# 4. barycentre distance never exceeds W1
_, W = pair_curvature(A, D, P); assert (barycentre_distance(A, H, P) <= W + 1e-9).all()
print("exactness checks passed")

def softmax(Z): Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)

def trial(seed, kind, n=64, dim=32):
    r = np.random.default_rng(seed); H = r.normal(size=(n, dim)); D = pairwise_distances(H)
    P = sample_pairs(n, 300, r)
    if kind == "unrelated":      # attention has nothing to do with the update
        A = softmax(2 * r.normal(size=(n, n))); H2 = H + .7 * r.normal(size=H.shape)
    else:                        # the update IS attention averaging, with per-token sharpness
        A = softmax(-D / r.uniform(.2, 3, size=(n, 1))); H2 = H + .7 * (A @ H) + .1 * r.normal(size=H.shape)
    D2 = pairwise_distances(H2); d = D[P[:, 0], P[:, 1]]; y = np.log(D2[P[:, 0], P[:, 1]] / d)
    k, _ = pair_curvature(A, D, P); b = barycentre_distance(A, H, P)
    return partial_spearman(k, y), partial_spearman(k, y, [d]), partial_spearman(k, y, [d, b])

for kind in ("unrelated", "averaging"):
    R = np.array([trial(s, kind) for s in range(20)])
    print(kind, "raw / given distance / given distance+barycentre:", R.mean(0).round(3), "sd", R.std(0).round(3))

for n in (64, 128):
    H = rng.normal(size=(n, 64)); D = pairwise_distances(H)
    A = np.tril(softmax(2 * rng.normal(size=(n, n)))); A /= A.sum(1, keepdims=True); P = sample_pairs(n, 300, rng)
    t = time.perf_counter(); pair_curvature(A, D, P); print(n, "tokens, ms per pair:", round((time.perf_counter() - t) / 300 * 1e3, 3))
