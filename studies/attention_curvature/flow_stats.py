"""Turns measure.py files into flow numbers. Negative = Ricci-like (higher curvature, pair moves closer)."""
import glob, os
import numpy as np
from attention_curvature import partial_spearman


def gap(P, vis):
    if vis:                                  # distance on the 14 x 14 patch grid
        a, b = (P - 1).T; return np.hypot(a // 14 - b // 14, a % 14 - b % 14)
    return np.abs(P[:, 0] - P[:, 1]).astype(float)


def text_numbers(path, vis):
    """dict of arrays: layer-level numbers (layers,) and per-head numbers (layers, heads) for one text."""
    z = {k: v.astype(np.float64) if k != "pairs" else v for k, v in np.load(path).items()}
    L, H, _ = z["kap"].shape; P = z["pairs"].astype(np.int64); g = gap(P, vis)
    ld = np.log(z["d"]); y = ld[1:] - ld[:-1]; lr = np.log(z["d_raw"]); yr = lr[1:] - lr[:-1]
    yn = np.log(z["dnoise"]) - ld[:-1, None]; out = {}
    def put(k, l, v): out.setdefault(k, np.full(L, np.nan))[l] = v
    extra = not np.isnan(z["oth"]).all()
    for l in range(L):
        d = z["d"][l]; m = lambda k: z[k][l].mean(0)
        for tag, k, b, dd, yy in (("real", m("kap"), m("bar"), d, y[l]), ("shuffled", m("shuf"), m("bshuf"), d, y[l]),
                                  ("knn", z["knn"][l], z["bknn"][l], d, y[l])) + \
                (((("othertext", m("oth"), m("both"), d, y[l]), ("rawstates", m("kraw"), m("braw"), z["d_raw"][l], yr[l]))) if extra else ()):
            put(tag + ".raw", l, partial_spearman(k, yy)); put(tag + ".dist", l, partial_spearman(k, yy, [dd, g]))
            put(tag + ".primary", l, partial_spearman(k, yy, [dd, g, b]))
        k, b = m("kap"), m("bar")
        put("real.pos", l, partial_spearman(k, y[l], [d, g, b, P.min(1)]))      # sensitivity: position in the text as well
        put("average.dist", l, partial_spearman(b, y[l], [d, g]))               # averaged-state distance on its own
        for tag, c in (("raw", []), ("dist", [d, g]), ("primary", [d, g, b])):
            put("noise." + tag, l, np.mean([partial_spearman(k, e, c) for e in yn[l]]))
    def heads(kk, bb, Y): return np.array([[partial_spearman(z[kk][l, h], Y[l], [z["d"][l], g, z[bb][l, h]]) for h in range(H)] for l in range(L)])
    out["head"] = heads("kap", "bar", y)
    out["head_noise"] = np.mean([heads("kap", "bar", yn[:, r]) for r in range(3)], 0)
    out["kappa"] = z["kap"].mean(2); out["kappa_low"] = np.quantile(z["kap"], .1, axis=2); out["diversity"] = z["diversity"]
    return out


def load_split(model, split, vis=False):
    c = f"results/stats/{model}_{split}.npz"; fs = sorted(glob.glob(f"results/flow/{model}/{split}_*.npz"))
    fs = [f for f in fs if ".tmp" not in f]
    if os.path.exists(c):
        z = np.load(c)
        if int(z["n"]) == len(fs): return {k: z[k] for k in z.files if k != "n"}
    R = [text_numbers(f, vis) for f in fs]; keys = set().union(*R)
    out = {k: np.stack([r.get(k, np.full_like(next(q[k] for q in R if k in q), np.nan)) for r in R]) for k in keys}
    os.makedirs("results/stats", exist_ok=True); np.savez(c, n=len(fs), **out); return out


def boot(x, B=4000, seed=0):
    """mean over texts with a 95% interval from resampling texts"""
    x = np.asarray(x); x = x[np.isfinite(x)]; r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (B, len(x)))].mean(1); return x.mean(), *np.quantile(m, [.025, .975])
