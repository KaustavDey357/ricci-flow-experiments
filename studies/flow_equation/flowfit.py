"""Fit g_{l+1} - g_l = -2a Ric + b g + c dq*dq (+ 2a-coupled Hessian of f) in the g_l-orthonormal frame."""
import numpy as np
import torch
from geometry import layer_geometry, to_frame, perelman

I2 = torch.eye(2)


def _vec(T):  # symmetric 2x2 -> 3 numbers whose dot product is the Frobenius product
    return torch.stack([T[:, 0, 0], T[:, 1, 1], T[:, 0, 1] * 2 ** 0.5], -1)


def _r2(y, cols, w):
    """Weighted least squares through normal equations on unit-length columns; coefficients and residual sum."""
    W = w[:, None]
    nrm = [((c * c * W).sum()).sqrt().clamp_min(1e-300) for c in cols]
    Z = [c / n for c, n in zip(cols, nrm)]
    G = torch.stack([torch.stack([(p * q * W).sum() for q in Z]) for p in Z])
    rhs = torch.stack([(p * y * W).sum() for p in Z])
    z = torch.linalg.pinv(G, rcond=1e-12, hermitian=True) @ rhs
    res = y - sum(zi * p for zi, p in zip(z, Z))
    return torch.stack([zi / n for zi, n in zip(z, nrm)]), (res * res * W).sum().item()


def roll_indices(n, parts, count, seed, periodic_u=False):
    """Moves of the grid that keep each field smooth but misplace it: shift along v (and u on a torus) by at
    least 10%, optionally mirror u. Used as the chance level for the Ricci term."""
    rng = np.random.default_rng(seed); base = np.arange(n * n).reshape(n, n); out = []
    draw = lambda: int(rng.integers(max(1, n // 10), n - n // 10 + 1))
    for _ in range(count):
        flip = bool(rng.integers(2)); b = np.roll(base, draw(), 1)
        b = np.roll(b, draw(), 0) if periodic_u else b
        b = b[::-1] if flip else b
        out.append((torch.tensor(np.concatenate([b.reshape(-1) + p * n * n for p in range(parts)])), flip))
    return out


def fit_layer(geo, gnext, dq, w, rolls=()):
    Li = geo["Li"]
    E = to_frame(Li, gnext - geo["g"])
    y = _vec(E); one = _vec(I2.expand(len(E), 2, 2))
    K = geo["K"][:, None] * one
    H = _vec(to_frame(Li, geo["hess"]))
    dqf = torch.einsum("nij,nj->ni", Li, dq); T = _vec(dqf[:, :, None] * dqf[:, None, :])
    size = geo["f"][:, None] * one
    tot = (w[:, None] * y ** 2).sum().item()
    _, r_b = _r2(y, [one], w)
    R = lambda cols: _r2(y, cols, w)
    out = {"change": tot ** 0.5, "r2_rescale": 1 - r_b / tot}
    c, r = R([K, one]); out["r2_ricci"] = 1 - r / r_b; out["a"] = -c[0].item() / 2
    c, r = R([K + H, one]); out["r2_wricci"] = 1 - r / r_b; out["a_w"] = -c[0].item() / 2
    _, r = R([size, one]); out["r2_size"] = 1 - r / r_b
    _, r_t = R([T, one]); out["r2_task"] = 1 - r_t / r_b
    c, r = R([K, one, T]); out["r2_full"] = 1 - r / r_b; out["a_full"] = -c[0].item() / 2; out["b_full"] = c[1].item(); out["c_full"] = c[2].item()
    c, r = R([K + H, one, T]); out["r2_wfull"] = 1 - r / r_b; out["a_wfull"] = -c[0].item() / 2
    # most that any direction-free (conformal) term, Ricci included, could explain on a surface
    tr = E.diagonal(dim1=-2, dim2=-1).mean(-1)
    out["ceiling"] = 1 - ((w[:, None] * (y - tr[:, None] * one) ** 2).sum().item()) / r_b
    lo, hi = torch.quantile(geo["K"], torch.tensor([.01, .99]))  # not pre-declared: guards against a few extreme values
    out["r2_ricci_clip"] = 1 - R([geo["K"].clamp(lo, hi)[:, None] * one, one])[1] / r_b
    ranks = lambda x: torch.argsort(torch.argsort(x)).double()
    a, b = ranks(geo["K"]), ranks(tr); out["spearman"] = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    if len(rolls):
        sg = torch.tensor([1., 1., -1.])
        n1 = [1 - R([K[i], one])[1] / r_b for i, _ in rolls]
        n2 = [1 - R([(K + H)[i] * (sg if fl else 1), one])[1] / r_b for i, fl in rolls]
        for nm, n_, v in (("ricci", n1, out["r2_ricci"]), ("wricci", n2, out["r2_wricci"])):
            out[f"null95_{nm}"] = float(np.quantile(n_, .95)); out[f"null50_{nm}"] = float(np.median(n_))
            out[f"p_{nm}"] = (1 + sum(x >= v for x in n_)) / (1 + len(n_))
    return out


def analyse(net, surf, emb, n_rolls=99):
    """Per-layer fits and per-layer geometric summaries of one network on one surface."""
    feats, q = net.jets(emb(surf["X"]))
    dq = torch.stack([q[(1, 0)], q[(0, 1)]], -1)
    geos = []
    for F in feats:
        try:
            geos.append(layer_geometry(F, surf["logdet"]))
        except Exception as e:  # metric collapsed beyond double precision
            geos.append(None); print("layer geometry failed:", str(e)[:80])
    rolls = roll_indices(surf["n"], surf["parts"], n_rolls, 0, surf["periodic_u"])
    fits = [None if g is None or h is None else fit_layer(g, h["g"], dq, surf["w"], rolls) for g, h in zip(geos, geos[1:])]
    summ = [None if g is None else {k: float(v) for k, v in perelman(g, surf["w"]).items()} |
            {"K_total": float((surf["w"] * g["f"].exp() * g["K"]).sum() * surf["area"]),
             "K_check": float(((g["K"] - g["K2"]).abs() / (g["K"].abs() + 1)).median()),
             "cond": float(torch.linalg.cond(g["g"]).max()),
             "K_p01": float(g["K"].quantile(.01)), "K_p99": float(g["K"].quantile(.99))} for g in geos]
    acc = float(((q[(0, 0)] > 0).double() == surf["y"]).double().mul(surf["w"]).sum())
    return fits, summ, acc
