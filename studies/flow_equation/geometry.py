"""Pullback metric, exact Gaussian curvature, weighted Ricci tensor and Perelman quantities from a feature jet."""
import math
import torch
from jets import diff, mul, compose, d_log, add, scale


def metric_jet(F):
    """Jets (order 2) of g_uu, g_uv, g_vv for the map jet F."""
    Fu, Fv = diff(F, 0), diff(F, 1)
    return tuple(mul(a, b, 2, "dot") for a, b in ((Fu, Fu), (Fu, Fv), (Fv, Fv)))


def logdet_jet(g):
    E, F, G = g
    return compose(add(mul(E, G, 2), scale(mul(F, F, 2), -1.0)), d_log)


def mat(g):
    E, F, G = (x[(0, 0)] for x in g)
    return torch.stack([torch.stack([E, F], -1), torch.stack([F, G], -1)], -2)


def christoffel(g):
    """Gamma[..., k, i, j] at the base point."""
    E, F, G = g
    z = [[E, F], [F, G]]
    dg = torch.stack([torch.stack([torch.stack([z[i][j][(1, 0)] if a == 0 else z[i][j][(0, 1)]
                      for a in (0, 1)], -1) for j in (0, 1)], -2) for i in (0, 1)], -3)  # [i,j,a] = d_a g_ij
    low = 0.5 * (dg.permute(0, 1, 3, 2) + dg - dg.permute(0, 3, 1, 2))  # [l,i,j]: d_j g_li + d_i g_lj - d_l g_ij
    return torch.einsum("nkl,nlij->nkij", torch.linalg.inv(mat(g)), low)


def curvature_gauss(F, g):
    """Gaussian curvature from the Gauss equation (second fundamental form in R^D)."""
    Fu, Fv = F[(1, 0)], F[(0, 1)]
    J = torch.stack([Fu, Fv], -1)
    ginv = torch.linalg.inv(mat(g))

    def normal(x):
        return x - torch.einsum("nda,nab,nb->nd", J, ginv, torch.einsum("nda,nd->na", J, x))
    a, b, c = normal(2 * F[(2, 0)]), normal(F[(1, 1)]), normal(2 * F[(0, 2)])
    return ((a * c).sum(-1) - (b * b).sum(-1)) / torch.linalg.det(mat(g))


def curvature_brioschi(g):
    """Gaussian curvature from the metric alone (independent check of curvature_gauss)."""
    E, F, G = g
    e, f, h = E[(0, 0)], F[(0, 0)], G[(0, 0)]
    Eu, Ev, Fu, Fv, Gu, Gv = E[(1, 0)], E[(0, 1)], F[(1, 0)], F[(0, 1)], G[(1, 0)], G[(0, 1)]
    Evv, Fuv, Guu = 2 * E[(0, 2)], F[(1, 1)], 2 * G[(2, 0)]
    m3 = lambda r: torch.stack([torch.stack(x, -1) for x in r], -2)
    A = m3([[-Evv / 2 + Fuv - Guu / 2, Eu / 2, Fu - Ev / 2], [Fv - Gu / 2, e, f], [Gv / 2, f, h]])
    B = m3([[torch.zeros_like(e), Ev / 2, Gu / 2], [Ev / 2, e, f], [Gu / 2, f, h]])
    return (torch.linalg.det(A) - torch.linalg.det(B)) / (e * h - f * f) ** 2


def layer_geometry(F, base_logdet):
    """Everything needed about one layer. base_logdet: jet of log det of the data surface's own metric,
    which fixes the data measure dm (uniform on the original surface)."""
    g = metric_jet(F)
    M = mat(g)
    K = curvature_gauss(F, g)
    # f = -log(dm/dV_g), up to a constant: half of logdet g - logdet base
    f = scale(add(logdet_jet(g), scale(base_logdet, -1.0)), 0.5)
    df = torch.stack([f[(1, 0)], f[(0, 1)]], -1)
    H = torch.stack([torch.stack([2 * f[(2, 0)], f[(1, 1)]], -1), torch.stack([f[(1, 1)], 2 * f[(0, 2)]], -1)], -2)
    H = H - torch.einsum("nk,nkij->nij", df, christoffel(g))
    Li = torch.linalg.inv(torch.linalg.cholesky(M))
    return {"g": M, "K": K, "K2": curvature_brioschi(g), "f": f[(0, 0)], "df": df, "hess": H, "Li": Li,
            "grad2": torch.einsum("nij,nj->ni", Li, df).pow(2).sum(-1)}


def to_frame(Li, T):
    return Li @ T @ Li.transpose(-1, -2)


def perelman(geo, w):
    """w: weights of the data measure dm (sum 1). Returns scale-free summaries of the layer."""
    r = torch.exp(geo["f"])              # dV_g / (A0 dm) with A0 the original area
    V = (w * r).sum()                    # area relative to the original surface
    K, A = geo["K"], V
    Kbar = (w * r * K).sum() / V
    F = (w * (2 * K + geo["grad2"])).sum()
    return {"area": V, "Kbar": Kbar, "F": F,
            "K_spread": ((w * r * (K - Kbar) ** 2).sum() / V).sqrt() * A,
            "F_scaled": F * torch.exp((w * geo["f"]).sum()),
            "density_entropy": torch.log(V) - (w * geo["f"]).sum(),
            "hamilton": (w * r * K * torch.log(K * A)).sum() if bool((K > 0).all()) else torch.tensor(float("nan")),
            "frac_K_pos": (w * (K > 0)).sum()}
