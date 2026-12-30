"""Checks added AFTER seeing the main results (exploratory): is the timing result just layer position, one dataset,
or something link length shows as well? And is the top-of-list advantage of curvature real?"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT.parents[1])]
from curvature_topology import data, geometry as g
from neural_networks import DNN
torch.set_num_threads(2)
KEY = ["data", "depth", "width", "seed", "labels"]; rng = np.random.default_rng(1)
L = pd.read_pickle(ROOT / "results/main_layers.pd")

cache = ROOT / "results/main_length.pd"
if not cache.exists():  # 99th percentile of relative link length and 1st of shared-neighbour overlap, per layer
    rows = []
    for f in sorted((ROOT / "results/main").glob("*.pkl")):
        r = pickle.loads(f.read_bytes()); j = dict(zip(KEY, r["job"]))
        X = data.load(j["data"], j["seed"])[2]
        torch.manual_seed(j["seed"]); net = DNN(X.shape[1], j["width"], j["depth"])
        for state, F in (("after", [X] + r["hidden"]), ("before", net.features(torch.tensor(X))[:-1])):
            for l, Z in enumerate(F):
                D = g.distances(Z); e = g.edge_measures(D, g.knn_adjacency(D, 25))
                rows.append({**j, "state": state, "layer": l, "len_p99": -np.quantile(e["length"], .99), "jac_p1": np.quantile(e["jaccard"], .01), "check": np.quantile(e["orc"], .01)})
    pd.DataFrame(rows).to_pickle(cache)
L = L.merge(pd.read_pickle(cache), on=KEY + ["state", "layer"], how="left")
m = L[L.state.isin(["before", "after"])]
print("rebuilt features match saved curvature, largest gap:", float((m.check - m.orc_p1).abs().max()))

def series(stat, labels="true", skip=None, only=None):
    out = []
    d = L[L.labels == labels]
    for key, q in d[d.state == "after"].groupby(KEY):
        if key[0] == skip or (only and key[0] != only): continue
        ref = d[(d.state == "before") & (d.data == key[0]) & (d.depth == key[1]) & (d.width == key[2])].sort_values(KEY + ["layer"])
        sd = np.concatenate([np.diff(v[stat]) for _, v in ref.groupby("seed")]).std()
        q = q.sort_values("layer"); drop = -np.diff(q[stat])
        ev = (np.diff(q.pieces) > 0) | (np.diff(q.loops_class0) < 0) | (np.diff(q.loops_class1) < 0)
        out.append((key, drop > 2 * sd, ev))
    return out
gap = lambda s, e: e[s].mean() - e[~s].mean() if s.any() and (~s).any() else np.nan
def ahead(x): return [(k, s[:-1], (e | np.append(e[1:], False))[1:]) for k, s, e in x]
def exact_next(x): return [(k, s[:-1], e[1:]) for k, s, e in x]                 # change only at l -> l+1
def same(x): return [(k, s, e) for k, s, e in x]                               # change at l-1 -> l, the step that made the spike
def test(x, null, perms=5000):
    S, E = np.concatenate([s for _, s, _ in x]), np.concatenate([e for *_, e in x]); o = gap(S, E); ks = [k for k, *_ in x]
    N = []
    for _ in range(perms):
        if null == "within": P = [rng.permutation(s) for _, s, _ in x]
        else:  # same layer position: exchange spike values at a fixed layer among networks of one dataset, depth and width
            P = [s.copy() for _, s, _ in x]
            for c in {k[:3] for k in ks}:
                ix = [i for i, k in enumerate(ks) if k[:3] == c]; M = np.array([P[i] for i in ix])
                M = rng.permuted(M, axis=0)
                for i, row in zip(ix, M): P[i] = row
        N.append(gap(np.concatenate(P), E))
    N = np.array(N); return f"spikes {S.sum():3d} events {E.sum():3d} after spike {E[S].mean():.2f} otherwise {E[~S].mean():.2f} diff {o:+.3f} chance {np.nanmean(N):+.3f} p {(1 + (N >= o - 1e-12).sum()) / (1 + perms):.4f}"
x = series("orc_p1")
print("\nTIMING, curvature spikes")
for n, y in (("within 2 layers", ahead(x)), ("next layer only", exact_next(x)), ("same step (not a prediction)", same(x))):
    for null in ("within", "same layer"): print(f"{n:30s} null={null:10s}", test(y, null))
print("\nother signals, within 2 layers")
for st in ("len_p99", "jac_p1"):
    for null in ("within", "same layer"): print(f"{st:30s} null={null:10s}", test(ahead(series(st)), null))
print("\nleave one dataset out / one dataset only")
for d in ("linked_rings", "nested_spirals", "ring_in_sphere"):
    print(f"without {d:20s}", test(ahead(series("orc_p1", skip=d)), "within")); print(f"only    {d:20s}", test(ahead(series("orc_p1", only=d)), "within"))
for s in (0, 1, 2): print("seed", s, test([q for q in ahead(x) if q[0][3] == s], "within"))
print("spikes by layer of", pd.Series(np.concatenate([np.flatnonzero(s) + 1 for k, s, _ in x if k[1] == 8])).value_counts().sort_index().to_dict(), "changes into layer", pd.Series(np.concatenate([np.flatnonzero(e) + 1 for k, _, e in x if k[1] == 8])).value_counts().sort_index().to_dict(), "(depth 8)")

K = pd.read_pickle(ROOT / "results/main_links.pd"); K = K[K.usable & (K.labels == "true") & (K.state == "after") & (K.horizon == 1)]
print("\nPLACE, differences over dataset-seed cells, mean [95% interval]")
for p in ("torn_", ""):
    for a in ("auc", "prec", "ap"):
        for other in ("length", "jaccard"):
            d = K.assign(d=K[f"{p}{a}_orc"] - K[f"{p}{a}_{other}"]).groupby(KEY).d.mean().groupby(["data", "seed"]).mean().dropna()
            b = d.to_numpy()[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            print(f"{p or 'cut_'}{a} curvature - {other}: {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}] by data", d.groupby("data").mean().round(3).to_dict())
