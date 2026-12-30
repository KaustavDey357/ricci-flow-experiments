"""Can the primary number find a planted curvature-driven update, and does it stay quiet under plain smoothing?"""
import numpy as np
from attention_curvature import *

def softmax(Z): Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)

def trial(seed, kind, n=48, dim=32):
    r = np.random.default_rng(seed); H = r.normal(size=(n, dim)); D = pairwise_distances(H)
    A = softmax(1.5 * r.normal(size=(n, n)) - D / r.uniform(.3, 3, size=(n, 1)))
    P = np.column_stack(np.triu_indices(n, 1)); k, _ = pair_curvature(A, D, P)
    if kind == "planted":            # each pair pulled together (or apart) in proportion to centred curvature
        K = np.zeros((n, n)); K[P[:, 0], P[:, 1]] = k - k.mean(); K += K.T
        U = -(K.sum(1, keepdims=True) * H - K @ H) / n
    elif kind == "attention":        # the update is attention averaging
        U = A @ H
    else:                            # smoothing toward the common mean, no attention or curvature
        U = H.mean(0) - H
    U *= .3 * np.linalg.norm(H) / np.linalg.norm(U)
    def score(U):
        H2 = H + U + .05 * np.random.default_rng(seed + 999).normal(size=H.shape)
        d = D[P[:, 0], P[:, 1]]; y = np.log(pairwise_distances(H2)[P[:, 0], P[:, 1]] / d)
        b = barycentre_distance(A, H, P)
        return [partial_spearman(k, y), partial_spearman(k, y, [d]), partial_spearman(k, y, [d, b])]
    N = r.normal(size=U.shape); N *= np.linalg.norm(U, axis=1, keepdims=True) / np.linalg.norm(N, axis=1, keepdims=True)
    return score(U) + score(N)

print("columns: raw, given distance, given distance+averaged-state distance | same three for matched noise")
for kind in ("planted", "attention", "smoothing"):
    R = np.array([trial(s, kind) for s in range(20)]); print(kind, R.mean(0).round(3), "sd", R.std(0).round(3))
