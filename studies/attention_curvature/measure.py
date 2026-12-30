"""Flow measurements for one model. Resumable: one file per (model, split, text).
python measure.py <model> [n_texts_per_split]"""
import os, sys, time
import numpy as np, torch
from attention_curvature import *
from models import *

torch.set_num_threads(1)
OUT = "results/flow"; N_PAIRS = 100; N_NOISE = 10; K = 6


def choose_pairs(ids, rng):
    """First token (sink / class token) left out; pairs holding the same word left out, since rotary models start them at distance 0."""
    P = sample_pairs(len(ids), 10 ** 9, rng)
    P = P[ids[P[:, 0]] != ids[P[:, 1]]]
    return P[rng.choice(len(P), N_PAIRS, replace=False)]


def one(raw, nrm, A, A_other, P, rng, extra):
    L, H, n, _ = A.shape; I, J = P.T; out = {}
    D = [pairwise_distances(x) for x in nrm]; DR = [pairwise_distances(x) for x in raw]
    out["d"] = np.array([x[I, J] for x in D]); out["d_raw"] = np.array([x[I, J] for x in DR])
    kap = np.full((L, H, N_PAIRS), np.nan); bar = kap.copy(); shuf = kap.copy(); bshuf = kap.copy()
    oth = kap.copy(); both = kap.copy(); kraw = kap.copy(); braw = kap.copy()
    knn = np.full((L, N_PAIRS), np.nan); bknn = knn.copy(); dn = np.full((L, N_NOISE, N_PAIRS), np.nan); erank = []
    for l in range(L):
        perm = np.r_[0, 1 + rng.permutation(n - 1)]
        for h in range(H):
            a = A[l, h]; kap[l, h], _ = pair_curvature(a, D[l], P); bar[l, h] = barycentre_distance(a, nrm[l], P)
            s = a[perm]; shuf[l, h], _ = pair_curvature(s, D[l], P); bshuf[l, h] = barycentre_distance(s, nrm[l], P)
            if extra:
                o = A_other[l, h]; oth[l, h], _ = pair_curvature(o, D[l], P); both[l, h] = barycentre_distance(o, nrm[l], P)
                kraw[l, h], _ = pair_curvature(a, DR[l], P); braw[l, h] = barycentre_distance(a, raw[l], P)
        # usual kNN curvature: uniform weight on the K nearest tokens, same distance, same pairs
        M = D[l].copy(); np.fill_diagonal(M, np.inf); U = np.zeros((n, n))
        np.put_along_axis(U, np.argsort(M, 1)[:, :K], 1 / K, 1)
        knn[l], _ = pair_curvature(U, D[l], P); bknn[l] = barycentre_distance(U, nrm[l], P)
        size = np.linalg.norm(nrm[l + 1] - nrm[l], axis=1, keepdims=True)
        for r in range(N_NOISE):
            z = rng.normal(size=nrm[l].shape); z *= size / np.linalg.norm(z, axis=1, keepdims=True)
            X = nrm[l] + z; dn[l, r] = np.linalg.norm(X[I] - X[J], axis=1)
    for x in nrm:                                   # token diversity, first token left out
        x = x[1:]; u = x / np.linalg.norm(x, axis=1, keepdims=True); s = np.linalg.svd(x, compute_uv=False); p = s / s.sum()
        c = u @ u.T; m = len(x)
        erank.append([np.exp(-(p * np.log(p + 1e-300)).sum()), (c.sum() - m) / (m * (m - 1))])
    out.update(kap=kap, bar=bar, shuf=shuf, bshuf=bshuf, oth=oth, both=both, kraw=kraw, braw=braw,
               knn=knn, bknn=bknn, dnoise=dn, diversity=np.array(erank), pairs=P)
    return {k: (v if k == "pairs" else v.astype(np.float32)) for k, v in out.items()}


if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30
    model = load(name); vis = name in VIS
    for split in ("test", "validation"):
        if vis:
            X, _ = images(split, 3); n_here = min(n, len(X)); order = np.random.default_rng(1).permutation(len(X))[:n_here]
            inp = [dict(pixel_values=X[i:i + 1]) for i in order]; ids = [np.arange(197)] * n_here
        else:
            W = windows(name, split, n); ids = list(W); inp = [dict(input_ids=torch.tensor(w[None])) for w in W]
        for t in range(len(inp)):
            f = f"{OUT}/{name}/{split}_{t:03d}.npz"
            if os.path.exists(f): continue
            t0 = time.time(); rng = np.random.default_rng([t, split == "test"])
            raw, nrm, A = states(model, inp[t]); extra = t % 3 == 0
            Ao = states(model, inp[(t + 1) % len(inp)])[2] if extra else None
            res = one(raw, nrm, A, Ao, choose_pairs(ids[t], rng), rng, extra)
            os.makedirs(os.path.dirname(f), exist_ok=True)
            np.savez_compressed(f + ".tmp.npz", **res); os.replace(f + ".tmp.npz", f)
            print(name, split, t, f"{time.time() - t0:.0f}s", flush=True)
