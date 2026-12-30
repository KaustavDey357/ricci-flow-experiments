"""Checks of the measuring tools. Nothing is trained."""
import itertools, sys, time
from pathlib import Path
import numpy as np, torch
sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]
from curvature_topology import geometry as g, shapes
from ricci_curvatures import Ricci_Curvature_Calculator as Ref
torch.set_num_threads(2)


def naive_h1(D, maxs):
    """Textbook boundary-matrix reduction, for tiny clouds."""
    n = len(D)
    S = [((D[a, b]), 1, (a, b)) for a, b in itertools.combinations(range(n), 2) if D[a, b] <= maxs]
    S += [(max(D[a, b], D[a, c], D[b, c]), 2, (a, b, c)) for a, b, c in itertools.combinations(range(n), 3)
          if max(D[a, b], D[a, c], D[b, c]) <= maxs]
    S += [(0.0, 0, (a,)) for a in range(n)]
    S.sort(key=lambda s: (s[0], s[1], s[2]))
    ix = {s[2]: q for q, s in enumerate(S)}
    low, out, killed, births = {}, [], set(), []
    for q, (d, dim, v) in enumerate(S):
        c = set(ix[f] for f in itertools.combinations(v, dim)) if dim else set()
        while c and max(c) in low:
            c ^= low[max(c)]
        if c:
            low[max(c)] = c
            if dim == 2:
                killed.add(max(c))
                if d > S[max(c)][0]: out.append((S[max(c)][0], d))
        elif dim == 1:
            births.append(q)
    out += [(S[q][0], np.inf) for q in births if q not in killed]
    return sorted(out)


rng = np.random.default_rng(0)
for trial in range(40):
    X = rng.normal(size=(16, 2)); D = g.distances(X).numpy()
    if trial % 2: D = np.round(D * 2)  # many ties, like hop distances
    m = [D.max(), np.median(D)][trial % 4 // 2]
    a, b = sorted(map(tuple, g.h1(D, m))), naive_h1(D, m)
    assert len(a) == len(b) and (not a or np.allclose(np.array(a), np.array(b))), (trial, a, b)
print("loops: 40 random clouds agree with the textbook algorithm")

X, _ = shapes.make("linked_rings", 300, 1)
D = g.distances(X); A = g.knn_adjacency(D, 12); e = g.edge_measures(D, A); R = Ref(A.numpy())
for mine, ref in (("orc", R.approx_ollivier_ricci()), ("forman", R.augmented_forman_ricci())):
    print(mine, "largest difference from the repo's code:", np.abs(np.asarray(ref.todense())[e["i"], e["j"]] - e[mine]).max())

print("\nshape, k, union pieces (truth), per class: pieces, most persistent loops as birth-death in hops")
for name, (_, truth) in shapes.SHAPES.items():
    for k in (10, 25, 50):
        for seed in (900, 901):
            X, y = shapes.make(name, 1000, seed)
            D = g.distances(X); A = g.knn_adjacency(D, k)
            row = []
            t = time.time()
            for c in (0, 1):
                Xc = X[y == c]; kc = max(5, k // 2)
                L = g.loops(Xc, kc); L = L[np.argsort(L[:, 0] - L[:, 1])][:3]
                row.append((int(g.components(g.knn_adjacency(g.distances(Xc), kc)).max() + 1), [f"{b:.0f}-{d:.0f}" for b, d in L]))
            print(name, k, g.components(A).max() + 1, f"({truth[2]})", row, "truth", truth[:2], f"{time.time()-t:.1f}s", flush=True)
