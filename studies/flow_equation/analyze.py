"""Tables for the pre-declared questions. Usage: analyze.py  -> results/summary.md"""
import json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).parent / "results"
runs = [json.loads(p.read_text()) for p in sorted((R / "runs").glob("*.json"))]
L, S, B = [], [], []
for r in runs:
    key = {k: r[k] for k in ("surface", "arm", "seed")}
    for state in ("untrained", "trained"):
        for l, f in enumerate(r[state]["fits"]):
            if f: L.append(key | {"state": state, "layer": l} | f)
        for l, f in enumerate(r[state]["summ"]):
            if f: S.append(key | {"state": state, "layer": l} | f)
    B += [key | b for b in r.get("bridge", [])]
A = pd.DataFrame([{k: r[k] for k in ("surface", "arm", "seed", "train_acc", "val_acc")} for r in runs])
L, S, B = map(pd.DataFrame, (L, S, B))
L.to_csv(R / "layers.csv", index=False); S.to_csv(R / "layer_geometry.csv", index=False); B.to_csv(R / "bridge.csv", index=False)
out = []
def w(title, df): out.append(f"\n## {title}\n\n```\n{df.to_string()}\n```"); 
w("Accuracy", A.groupby(["arm", "surface"])[["train_acc", "val_acc"]].agg(["min", "mean"]).round(3))

# pre-declared rule, per network: median over layers, sign, chance level
def net(g, t):
    r2, a, n, p = {"ricci": ("r2_ricci", "a", "null95_ricci", "p_ricci"), "wricci": ("r2_wricci", "a_w", "null95_wricci", "p_wricci")}[t]
    return pd.Series({"share": g[r2].median(), "max": g[r2].max(), "a>0": (g[a] > 0).mean(), "a_med": g[a].median(), "null95": g[n].median(),
                      "layers p<.05 & a>0": ((g[p] < .05) & (g[a] > 0)).mean(), "ceiling": g.ceiling.median(), "share of ceiling": (g[r2] / g.ceiling).median()})
for t in ("ricci", "wricci"):
    N = L.groupby(["state", "arm", "surface", "seed"]).apply(lambda g: net(g, t), include_groups=False)
    w(f"{t}: per network, then mean over seeds", N.groupby(["state", "arm", "surface"]).mean().round(3))
    m = N.loc["trained"].loc["res01"].reset_index() if "res01" in A.arm.values else None
    if m is not None:
        m["yes"] = (m.share >= .25) & (m.a_med > 0) & (m.share > m.null95)
        yes = m.groupby("surface").yes.all(); no = m.groupby("surface").share.median() < .10
        out.append(f"\n**Rule, {t}, step 0.1:** yes on {yes.sum()} of {len(yes)} surfaces, under 10% on {no.sum()} -> " +
                   ("SUPPORTED" if yes.sum() >= 3 else "NOT SUPPORTED" if no.sum() >= 3 else "MIXED"))
w("Other terms (median over layers and seeds, share left after b)", L.groupby(["state", "arm"])[["change", "r2_rescale", "r2_ricci", "r2_ricci_clip", "r2_wricci", "r2_size", "r2_task", "r2_full", "r2_wfull", "ceiling", "spearman"]].median().round(3))
L["extra_ricci"] = L.r2_full - L.r2_task; L["extra_wricci"] = L.r2_wfull - L.r2_task
w("Share Ricci adds on top of the task term", L.groupby(["state", "arm"])[["extra_ricci", "extra_wricci"]].median().round(4))

# one-way quantities
rng = np.random.default_rng(0); rows = []
for (st, arm, sf, sd), g in S.groupby(["state", "arm", "surface", "seed"]):
    g = g.sort_values("layer")
    for q in ("K_spread", "hamilton", "F_scaled", "density_entropy", "F"):
        x = g[q].to_numpy()
        if not np.isfinite(x).all():
            rows.append((st, arm, sf, q, np.nan, np.nan, np.nan, np.nan)); continue
        d = np.diff(x); sh = [np.diff(rng.permutation(x)) for _ in range(200)]
        rows.append((st, arm, sf, q, (d > 0).all(), (d < 0).all(), (d > 0).mean(), np.mean([(s > 0).all() or (s < 0).all() for s in sh])))
M = pd.DataFrame(rows, columns=["state", "arm", "surface", "quantity", "always up", "always down", "share of steps up", "shuffled"])
M[["always up", "always down"]] = M[["always up", "always down"]].astype(float)
M["defined"] = M["share of steps up"].notna()
w("One-way quantities: share of networks (K_spread excludes nothing)", M.groupby(["quantity", "state", "arm"])[["defined", "always up", "always down", "share of steps up", "shuffled"]].mean().round(2))

if len(B):
    w("Graph curvature vs exact curvature (Spearman, median over layers)", B.pivot_table(index=["surface", "arm"], columns=["kind", "k"], values="rho_K", aggfunc="median").round(2))
    w("Same by layer", B[B.k == 100].pivot_table(index="layer", columns=["kind", "arm"], values="rho_K", aggfunc="median").round(2))
    C = B.dropna(subset=["paper_coef"]); C = C[C.k == 50]
    w("Paper's layer coefficient vs exact counterpart (median over layers)", C.groupby(["kind", "arm"])[["paper_coef", "exact_coef", "exact_rank", "rho_eta"]].median().round(3))
    w("Across layers: do the two coefficients agree? (Spearman)", C.groupby(["kind", "arm"]).apply(lambda g: pd.Series({"n": len(g), "rho": g.paper_coef.corr(g.exact_rank, method="spearman")}), include_groups=False).round(2))
w("Numerical checks", S.groupby(["state", "arm"])[["K_check", "cond", "K_total"]].agg(["median", "max"]).round(8))
(R / "summary.md").write_text(f"# Idea 2 results, {len(runs)} of 144 networks\n" + "\n".join(out)); print(f"# {len(runs)} runs\n" + "\n".join(out))
