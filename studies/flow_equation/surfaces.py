"""Four data surfaces with a known chart, quadrature weights, labels and a fixed embedding in R^D."""
import math
import numpy as np
import torch
from jets import var, compose, mul, add, scale, stack, linear, const_like, d_sin, d_cos, d_tanh
from geometry import metric_jet, logdet_jet, mat

torch.set_default_dtype(torch.float64)
NAMES = ["sphere", "torus", "linked_tori", "swiss_roll"]
PI = math.pi


def _sphere(U, V):
    s = compose(U, d_sin)
    return stack([mul(s, compose(V, d_cos)), mul(s, compose(V, d_sin)), compose(U, d_cos)])


def _torus(U, V, R=1.0, r=0.4):
    ring = add(scale(compose(U, d_cos), r), const_like(U, R))
    return stack([mul(ring, compose(V, d_cos)), mul(ring, compose(V, d_sin)), scale(compose(U, d_sin), r)])


def _torus2(U, V):  # the first torus rotated a quarter turn and shifted, so the two are linked
    T = _torus(U, V)
    P = torch.tensor([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
    return linear(T, P, torch.tensor([1.0, 0, 0]))


def _swiss(U, V):
    c = 1 / 8.0
    return stack([scale(mul(U, compose(U, d_cos)), c), V, scale(mul(U, compose(U, d_sin)), c)])


PARTS = {
    "sphere": [(_sphere, (0, PI), (0, 2 * PI), 0, 1)],
    "torus": [(_torus, (0, 2 * PI), (0, 2 * PI), 1, 1)],
    "linked_tori": [(_torus, (0, 2 * PI), (0, 2 * PI), 1, 1), (_torus2, (0, 2 * PI), (0, 2 * PI), 1, 1)],
    "swiss_roll": [(_swiss, (1.5 * PI, 4.5 * PI), (-1, 1), 0, 0)],
}
EULER = {"sphere": 2, "torus": 0}


def labels(name, part, u, v):
    if name == "sphere":
        return (torch.sin(2 * v + 4 * torch.cos(u)) > 0).double()
    if name == "torus":
        return (torch.sin(u + 2 * v) > 0).double()
    if name == "linked_tori":
        return torch.full_like(u, float(part))
    return (torch.sin((u - 1.5 * PI) / (3 * PI) * 4 * PI) > 0).double()


class Embedding:
    """Random isometry into R^D followed by a mild smooth bend: y = Qx + amp * tanh(Bx + c)."""
    def __init__(self, D=32, seed=0, amp=0.15):
        rng = torch.Generator().manual_seed(1000 + seed)
        self.Q = torch.linalg.qr(torch.randn(D, 3, generator=rng))[0]
        self.B = torch.randn(D, 3, generator=rng)
        self.c = torch.randn(D, generator=rng)
        self.amp = amp

    def __call__(self, X):
        bend = scale(compose(linear(X, self.B, self.c), d_tanh), self.amp)
        return add(linear(X, self.Q), bend)


def _axis(lo, hi, n, periodic):
    if periodic:
        return lo + (hi - lo) * (torch.arange(n) + 0.5) / n, torch.full((n,), (hi - lo) / n)
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor(lo + (hi - lo) * (x + 1) / 2), torch.tensor(w * (hi - lo) / 2)


def grid(name, n=48):
    """Quadrature grid. Returns X jet in R^3, weights of the uniform measure, labels, logdet jet, part ids."""
    out = []
    for p, (fn, ur, vr, pu, pv) in enumerate(PARTS[name]):
        u, wu = _axis(*ur, n, pu); v, wv = _axis(*vr, n, pv)
        uu, vv = (x.reshape(-1) for x in torch.meshgrid(u, v, indexing="ij"))
        w = (wu[:, None] * wv[None, :]).reshape(-1)
        X = fn(*var(uu, vv)); g = metric_jet(X)
        out.append((X, w * torch.linalg.det(mat(g)).sqrt(), labels(name, p, uu, vv), logdet_jet(g),
                    torch.full_like(uu, p)))
    X = {k: torch.cat([o[0][k] for o in out]) for k in out[0][0]}
    L = {k: torch.cat([o[3][k] for o in out]) for k in out[0][3]}
    w = torch.cat([o[1] for o in out])
    return {"X": X, "w": w / w.sum(), "area": w.sum().item(), "y": torch.cat([o[2] for o in out]), "logdet": L,
            "part": torch.cat([o[4] for o in out]), "n": n, "parts": len(out),
            "periodic_u": bool(PARTS[name][0][3])}


def sample(name, n, seed):
    """n points uniform on the original surface (rejection sampling on the area element)."""
    rng = torch.Generator().manual_seed(seed)
    out, parts = [], PARTS[name]
    for p, (fn, ur, vr, _, _) in enumerate(parts):
        m = n // len(parts)
        u = ur[0] + (ur[1] - ur[0]) * torch.rand(20 * m, generator=rng)
        v = vr[0] + (vr[1] - vr[0]) * torch.rand(20 * m, generator=rng)
        X = fn(*var(u, v)); J = torch.linalg.det(mat(metric_jet(X))).sqrt()
        keep = (torch.rand(20 * m, generator=rng) < J / J.max()).nonzero()[:m, 0]
        assert len(keep) == m
        out.append((u[keep], v[keep], X[(0, 0)][keep], labels(name, p, u[keep], v[keep]), torch.full((m,), float(p))))
    return [torch.cat(x) for x in zip(*out)]
