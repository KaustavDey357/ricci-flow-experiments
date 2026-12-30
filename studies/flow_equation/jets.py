"""Exact derivatives of a map (u, v) -> R^D up to third order, carried through a network layer by layer.

A jet is a dict {(i, j): tensor} of Taylor coefficients of u^i v^j, i + j <= ORDER.
Partial derivatives are coefficient * i! * j!. No finite differences and no autograd are involved.
"""
import math
import torch

ORDER = 3
IDX = [(i, j) for s in range(ORDER + 1) for i in range(s, -1, -1) for j in [s - i]]


def var(u, v):
    z, o = torch.zeros_like(u), torch.ones_like(u)
    U = {k: z for k in IDX}; V = dict(U)
    U[(0, 0)], U[(1, 0)] = u, o
    V[(0, 0)], V[(0, 1)] = v, o
    return U, V


def const_like(a, c):
    out = {k: torch.zeros_like(x) for k, x in a.items()}
    out[(0, 0)] = out[(0, 0)] + c
    return out


def add(*js):
    keys = set.intersection(*[set(j) for j in js])
    return {k: sum(j[k] for j in js) for k in keys}


def scale(a, c):
    return {k: x * c for k, x in a.items()}


def mul(a, b, order=ORDER, reduce=None):
    """Product of two jets truncated at `order`; reduce='dot' sums over the feature axis."""
    out = {}
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            if i + j + k + l <= order:
                t = (x * y).sum(-1) if reduce == "dot" else x * y
                key = (i + k, j + l)
                out[key] = out[key] + t if key in out else t
    return out


def diff(a, axis):
    """Jet of the partial derivative (one order lower)."""
    out = {}
    for (i, j), x in a.items():
        if axis == 0 and i > 0:
            out[(i - 1, j)] = i * x
        if axis == 1 and j > 0:
            out[(i, j - 1)] = j * x
    return out


def compose(a, derivs):
    """Elementwise function with derivs(x0) = (f, f', f'', f''') applied to a jet."""
    order = max(i + j for i, j in a)
    f = derivs(a[(0, 0)])
    p = {k: x for k, x in a.items() if k != (0, 0)}
    out = {k: f[1] * x for k, x in p.items()}
    out[(0, 0)] = f[0]
    pw = p
    for n in range(2, order + 1):
        pw = mul(pw, p, order)
        for k, x in pw.items():
            out[k] = out[k] + f[n] / math.factorial(n) * x
    return out


def linear(a, W, b=None):
    """x -> x W^T + b on the feature axis."""
    out = {k: x @ W.T for k, x in a.items()}
    if b is not None:
        out[(0, 0)] = out[(0, 0)] + b
    return out


def stack(js):
    return {k: torch.stack([j[k] for j in js], -1) for k in js[0]}


# ---- elementwise functions with three derivatives ----
def d_sin(x):
    s, c = torch.sin(x), torch.cos(x); return s, c, -s, -c


def d_cos(x):
    s, c = torch.sin(x), torch.cos(x); return c, -s, -c, s


def d_tanh(x):
    t = torch.tanh(x); d = 1 - t * t; return t, d, -2 * t * d, d * (6 * t * t - 2)


def d_softplus(x):
    s = torch.sigmoid(x); d = s * (1 - s)
    return torch.nn.functional.softplus(x), s, d, d * (1 - 2 * s)


def d_gelu(x):
    phi = torch.exp(-x * x / 2) / math.sqrt(2 * math.pi); Phi = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    return x * Phi, Phi + x * phi, phi * (2 - x * x), phi * (x ** 3 - 4 * x)


def d_relu(x):  # inside a linear piece; the jumps between pieces are not seen
    z = torch.zeros_like(x); return torch.relu(x), (x > 0).to(x), z, z


def d_log(x):
    return torch.log(x), 1 / x, -1 / x ** 2, 2 / x ** 3


ACT = {"gelu": d_gelu, "softplus": d_softplus, "tanh": d_tanh, "relu": d_relu}
