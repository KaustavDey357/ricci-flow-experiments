"""Measurements for Idea 3: kNN graph, edge curvature, components and loops of a layer's features.

Same graph and curvature definitions as the paper's repo (symmetric kNN, approx-Ollivier, augmented
Forman), vectorised and in float64 so near-ties are ordered correctly."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

HERE = Path(__file__).resolve().parent


def _ph1_lib():
    build = Path.home() / ".cache" / "idea3"
    so = build / "ph1.so"
    src = HERE / "ph1.cpp"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        build.mkdir(parents=True, exist_ok=True)
        tmp = build / f"ph1.{__import__('os').getpid()}.so"
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(tmp)], check=True)
        tmp.replace(so)
    lib = ctypes.CDLL(str(so))
    lib.ph1.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_int]
    return lib


_LIB = None


def h1(D, max_scale):
    """(birth, death) of every loop class with positive persistence, up to max_scale."""
    global _LIB
    _LIB = _LIB or _ph1_lib()
    D = np.ascontiguousarray(D, dtype=np.float64)
    cap = 20000
    out = np.empty((cap, 2))
    m = _LIB.ph1(len(D), D.ctypes.data, float(max_scale), out.ctypes.data, cap)
    if m == cap:
        raise RuntimeError("too many loop classes")
    return out[:m].copy()


def distances(X):
    X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    return torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist")


def knn_adjacency(D, k):
    D = D.clone()
    D.fill_diagonal_(float("inf"))
    A = torch.zeros_like(D)
    A.scatter_(1, D.topk(k, dim=1, largest=False).indices, 1.0)
    return torch.maximum(A, A.T)


def edge_measures(D, A):
    """One row per undirected edge: ends, length (in units of the layer's mean distance), curvatures, overlap."""
    deg = A.sum(1)
    i, j = torch.triu(A, 1).nonzero(as_tuple=True)
    T = (A @ A)[i, j]
    di, dj = deg[i], deg[j]
    mx, mn = torch.maximum(di, dj), torch.minimum(di, dj)
    base = 1 - 1 / di - 1 / dj
    orc = 0.5 * T / mx - 0.5 * ((base - T / mn).clamp(min=0) + (base - T / mx).clamp(min=0) - T / mx)
    n = len(D)
    return {"i": i.numpy(), "j": j.numpy(), "length": (D[i, j] / (D.sum() / (n * (n - 1)))).numpy(),
            "orc": orc.numpy(), "forman": (4 - di - dj + 3 * T).numpy(),
            "jaccard": (T / (di + dj - T)).numpy()}


def components(A):
    return connected_components(csr_matrix(A.numpy()), directed=False)[1]


def hops(A):
    return shortest_path(csr_matrix(A.numpy()), unweighted=True, directed=False)


def loops(X, k, landmarks=250, seed=0):
    """Persistent loops of one class: Rips on hop distances of its own kNN graph (as in Naitzat et al.).

    Returns (birth, death) in hops, divided by nothing. Components are handled together: pairs in
    different components are infinitely far apart. Landmarks keep the cost bounded."""
    A = knn_adjacency(distances(X), k)
    H = shortest_path(csr_matrix(A.numpy()), unweighted=True, directed=False)
    if landmarks and len(H) > landmarks:  # farthest-point sample, so thin parts stay covered
        pick = [seed % len(H)]
        d = H[pick[0]].copy()
        for _ in range(landmarks - 1):
            pick.append(int(np.argmax(np.where(np.isinf(d), 1e9, d))))
            d = np.minimum(d, H[pick[-1]])
        H = H[np.ix_(pick, pick)]
    finite = H[np.isfinite(H)]
    return h1(H, finite.max())


def duplicate_share(X):
    """Share of points sitting exactly on an earlier point (collapsed features make kNN graphs arbitrary)."""
    X = np.asarray(X)
    return 1 - len(np.unique(X, axis=0)) / len(X)
