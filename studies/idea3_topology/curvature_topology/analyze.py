"""Tests 1 (place) and 2 (timing) exactly as fixed in ml_pipeline/PIPELINE.md. python analyze.py [main|pilot]"""
import pickle, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "main"
KEY = ["data", "depth", "width", "seed", "labels"]
rng = np.random.default_rng(0)

links, layers, nets = [], [], []
for f in sorted((ROOT / "results" / RUN).glob("*.pkl")):
    r = pickle.loads(f.read_bytes()); j = dict(zip(KEY, r["job"]))
    ok = j["labels"] == "random" or r["train_acc"] >= (.80 if "cifar" in j["data"] else .95)
    nets.append({**j, "train": r["train_acc"], "val": r["val_acc"], "ok": ok})
    for state in ("before", "after", "shuffled", "after_k10", "after_k50"):
        if state in r:
            links += [{**j, "ok": ok, "state": state, **t} for t in r[state][1]]
            layers += [{**j, "ok": ok, "state": state, **t} for t in r[state][0]]
links, layers, nets = map(pd.DataFrame, (links, layers, nets))
print(len(nets), "networks;", int(nets.ok.sum()), "usable")
print(nets.groupby(["labels", "data", "depth", "width"])[["train", "val"]].mean().round(3).to_string())
print("excluded:", nets[~nets.ok][KEY].to_string())


def boot(cells, n=10000):
    """Mean and 95% interval over dataset-seed cells."""
    v = cells.dropna().to_numpy()
    if len(v) < 3: return np.nan, np.nan, np.nan, len(v)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return v.mean(), *np.quantile(b, [.025, .975]), len(v)


def place(d, p):
    """Average transitions within a network, networks within a dataset-seed cell, then bootstrap cells."""
    c = lambda n: f"{p}auc_{n}"
    d = d.assign(diff=d[c("orc")] - d[c("length")], diff_forman=d[c("forman")] - d[c("length")], diff_jac=d[c("orc")] - d[c("jaccard")],
                 dap=d[f"{p}ap_orc"] - d[f"{p}ap_length"] if f"{p}ap_orc" in d else np.nan)
    cols = {"curvature AUC": c("orc"), "Forman AUC": c("forman"), "length AUC": c("length"), "overlap AUC": c("jaccard"),
            "1a curvature - length": "diff", "Forman - length": "diff_forman", "curvature - overlap": "diff_jac",
            "1b curvature | equal length": c("orc_given_length"), "length | equal curvature": c("length_given_orc"), "curvature | equal overlap": c("orc_given_jaccard"),
            "1c curvature among lost": c("orc_lost"), "length among lost": c("length_lost"), "curvature among between-class": c("orc_cross"), "length among between-class": c("length_cross"),
            "precision=recall curvature": f"{p}prec_orc", "precision=recall length": f"{p}prec_length", "avg precision curvature": f"{p}ap_orc", "avg precision length": f"{p}ap_length"}
    cols = {k: v for k, v in cols.items() if v in d}
    d = d[d[c("orc")].notna()]
    cell = d.groupby(KEY)[list(cols.values())].mean().groupby(["data", "seed"]).mean()
    out = pd.DataFrame({k: boot(cell[v]) for k, v in cols.items()}, index=["mean", "low", "high", "cells"]).T.round(3)
    by = cell.groupby("data")[[c("orc"), c("length"), "diff"]].mean().round(3) if len(cell) else None
    return out, by


L = links[links.ok & links.usable]
base = (L.labels == "true") & (L.state == "after") & (L.horizon == 1)
print("\nlayer transitions left out for collapsed points:", int((links.ok & ~links.usable).sum()), "of", int(links.ok.sum()))
for p, title in (("torn_", "TORN LINKS (primary)"), ("", "CUT LINKS (original outcome)")):
    o, by = place(L[base], p)
    s = L[base].groupby("data").agg(transitions=("cut", "size"), scored=(f"{p}auc_orc", "count"), links=(f"{p}cut", "mean"), between=(f"{p}cut_cross_share", "mean"))
    print(f"\n=== {title}\n{o.to_string()}\n{s.join(by).round(3).to_string() if by is not None else s}")
print("\ntorn links per transition, real vs matched noise vs before training")
print(pd.DataFrame({"real": L[base].groupby("data").torn_cut.mean(), "noise": L[base].groupby("data").noisetorn_cut.mean(),
      "before": L[(L.labels == "true") & (L.state == "before") & (L.horizon == 1)].groupby("data").torn_cut.mean()}).round(1).to_string())
print("\n=== torn links, other conditions: mean [low, high] of curvature - length, curvature AUC, curvature | equal length")
conds = {"before training": (L.labels == "true") & (L.state == "before") & (L.horizon == 1), "random labels": (L.labels == "random") & (L.state == "after") & (L.horizon == 1),
         "shuffled layers": (L.labels == "true") & (L.state == "shuffled"), "two layers ahead": (L.labels == "true") & (L.state == "after") & (L.horizon == 2),
         "k=10": (L.state == "after_k10") & (L.horizon == 1), "k=50": (L.state == "after_k50") & (L.horizon == 1), "without input layer": base & (L.layer > 0),
         **{f"depth {d} width {w}": base & (L.depth == d) & (L.width == w) for d, w in ((4, 25), (8, 25), (16, 25), (8, 100))}}
for n, m in conds.items():
    if m.any():
        o = place(L[m], "torn_")[0]
        print(f"{n:22s}", " ".join("{:+.3f} [{:+.3f}, {:+.3f}] n={:.0f} |".format(*o.loc[q]) for q in ("1a curvature - length", "curvature AUC", "1b curvature | equal length")))


def timing(state, labels, stat="orc_p1", event="topology", perms=10000):
    """Spike at l: stat falls by > 2 SD of the pre-training jumps (same dataset, depth, width). Event within l->l+1 or l+1->l+2."""
    d = layers[layers.ok & (layers.labels == labels)]
    nets_ = []
    for key, q in d[d.state == state].groupby(KEY):
        ref = d[(d.state == "before") & (d.data == key[0]) & (d.depth == key[1]) & (d.width == key[2])].sort_values(KEY + ["layer"])
        sd = np.concatenate([np.diff(v[stat]) for _, v in ref.groupby("seed")]).std()
        q = q.sort_values("layer"); drop = -np.diff(q[stat])      # drop[l-1] = fall from l-1 to l
        if event == "topology":
            ev = (np.diff(q.pieces) > 0) | (np.diff(q.loops_class0) < 0) | (np.diff(q.loops_class1) < 0)
        else:
            t = links[(links.state == state) & (links.horizon == 1)]
            for a, b in zip(KEY, key): t = t[t[a] == b]
            ev = t.sort_values("layer").torn_cut.to_numpy() >= 10
        near = ev | np.append(ev[1:], False)                       # near[l]: change at l->l+1 or l+1->l+2
        nets_.append((drop[:-1] > 2 * sd, near[1:]))               # l = 1 .. depth-1
    f = lambda S: (np.concatenate(S), np.concatenate([n for _, n in nets_]))
    S, E = f([s for s, _ in nets_])
    gap = lambda S: E[S].mean() - E[~S].mean() if S.any() and (~S).any() else np.nan
    obs = gap(S)
    null = np.array([gap(np.concatenate([rng.permutation(s) for s, _ in nets_])) for _ in range(perms)])
    return {"positions": len(S), "spikes": int(S.sum()), "events": int(E.sum()), "after spike": E[S].mean() if S.any() else np.nan, "after none": E[~S].mean(),
            "difference": obs, "chance": np.nanmean(null), "p": (1 + (null >= obs - 1e-12).sum()) / (1 + perms)}


print("\n=== TIMING (primary: first row)")
rows = {}
for n, a in {"1st percentile, topology change": {}, "single most negative link": {"stat": "orc_min"}, "Forman 1st percentile": {"stat": "forman_p1"},
             "1st percentile, tearing burst": {"event": "tear"}, "before training": {"state": "before"}, "random labels": {"labels": "random"}}.items():
    a = {"state": "after", "labels": "true", **a}
    if (layers.labels == a["labels"]).any(): rows[n] = timing(**a)
print(pd.DataFrame(rows).T.round(3).to_string())
A = layers[(layers.state == "after") & (layers.labels == "true") & layers.ok]
print("\nlayers with rising pieces / lost loops, by dataset")
ev = A.sort_values(KEY + ["layer"]).groupby(KEY).apply(lambda q: pd.Series({"pieces up": (np.diff(q.pieces) > 0).sum(), "loops lost": ((np.diff(q.loops_class0) < 0) | (np.diff(q.loops_class1) < 0)).sum()}), include_groups=False)
print(ev.groupby("data").sum().to_string())
links.to_pickle(ROOT / "results" / f"{RUN}_links.pd"); layers.to_pickle(ROOT / "results" / f"{RUN}_layers.pd")
