"""Pilot only (seed 900): how close do networks come to cutting the cloud?"""
import sys, pickle; from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT.parents[1])]
from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import shortest_path
from curvature_topology import data, geometry as g
torch.set_num_threads(2)
for f in sorted((ROOT / "results/pilot").glob("*.pkl")):
    r = pickle.loads(f.read_bytes()); L = r["after"][0]
    print("\n" + f.stem)
    for c in ("pieces", "cross_links", "pieces_class0", "pieces_class1", "loops_class0", "loops_class1"): print(f"  {c:14s}", [q[c] for q in L])
    print("  orc p1        ", [round(q["orc_p1"], 2) for q in L], "before", [round(q["orc_p1"], 2) for q in r["before"][0]])
    for k in (10, 50): print(f"  k{k} pieces", [q["pieces"] for q in r[f"after_k{k}"][0]], "cut", [q["cut"] for q in r[f"after_k{k}"][1] if q["horizon"] == 1])
    Xv, y = data.load(r["job"][0], 900)[2:]
    F = [Xv] + r["hidden"]; far = {3: [], 4: [], 6: []}; A = None
    for X in F:
        B = g.knn_adjacency(g.distances(X), 25).numpy(); H = shortest_path(csr_matrix(B), unweighted=True, directed=False)
        if A is not None:
            for h in far: far[h].append((int((H[A] >= h).sum()), round(float((y[A[0]] != y[A[1]])[H[A] >= h].mean()), 2) if (H[A] >= h).any() else None))
        A = np.triu(B, 1).nonzero()
    for h in far: print(f"  torn to >= {h} hops (count, between-class share)", far[h])
