"""Part A, written before any model had been compared with robustness. Usage: analyse_a.py [--partial]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from zoo_list import ZOO
H = Path(__file__).parent
cat = pd.read_csv(H / "ml_pipeline/catalogue.csv").set_index("name")


def load():
    R = []
    for n in ZOO:
        p = H / "results/zoo" / f"{n}.json"
        if not p.exists(): continue
        j = json.load(open(p)); d = pd.DataFrame(j["rows"]); L = d.layer.max(); late = d.layer > L - round(L / 3)
        o = d[(d.k == 50) & (d.kind == "approx_orc")]; late = late.loc[o.index]; f = d[d.kind == "aug_forman"]; m = lambda q, c: q.groupby("draw")[c].mean()
        r = dict(name=n, family=cat.family[n], clean=cat.clean[n], aa=cat.aa[n], extra=bool(cat.extra[n]), silu=ZOO[n][2] == "dm", clean_ours=100 * np.mean(j["clean"]),
                 flow_d0=m(o, "unique_excess")[0], flow_d1=m(o, "unique_excess")[1], flow=o.unique_excess.mean(), flow_late=o[late].unique_excess.mean(),
                 flow_k20=d[(d.k == 20)].unique_excess.mean(), hop=o.hop_excess.mean(), hop_raw=o.hop.mean(),
                 curv_sd_late=o[late].edge_curv_sd.mean(), purity_last=o[o.layer == L].purity.mean(), kept=o.kept.mean())
        r["flow_forman"] = f["unique"].mean(); R.append(r)
    return pd.DataFrame(R)


def partial(d, v, covs, perms=20000, seed=0):
    """Partial Spearman of v with robust accuracy; ranks and residuals are taken inside each family. Permutation p-value."""
    a, b, df = [], [], 0
    for _, g in d.groupby("family"):
        if len(g) < 5: continue
        rk = lambda c: rankdata(g[c].astype(float)); M = np.column_stack([np.ones(len(g))] + [rk(c) for c in covs])
        res = lambda y: y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
        x, y = res(rk(v)), res(rk("aa")); a.append(x / np.linalg.norm(x)); b.append(y / np.linalg.norm(y)); df += len(g)
    if not a: return dict(n=df, rho=np.nan, p=np.nan)
    rho = np.mean([x @ y for x, y in zip(a, b)]); g = np.random.default_rng(seed)
    null = np.array([np.mean([g.permutation(x) @ y for x, y in zip(a, b)]) for _ in range(perms)])
    return dict(n=df, rho=rho, p=(1 + (abs(null) >= abs(rho)).sum()) / (perms + 1))


if __name__ == "__main__":
    d = load(); d.to_csv(H / "results/part_a_models.csv", index=False)
    print(len(d), "models; largest gap to the published clean accuracy", round((d.clean_ours - d.clean).abs().max(), 2))
    if len(d) < 32 and "--partial" not in sys.argv: sys.exit("not complete")
    if "--partial" in sys.argv:          # progress only: no look at the relation with robustness before all models are in
        print(d[["name", "clean", "clean_ours", "flow_d0", "flow_d1"]].round(3)); sys.exit()
    print(d[["name", "clean", "aa", "flow", "flow_late", "hop", "curv_sd_late", "purity_last"]].round(3).to_string())
    print("agreement between image draws (Pearson)", round(d.flow_d0.corr(d.flow_d1), 2), "SD between models", round(d.flow.std(), 4), "SD between draws", round((d.flow_d0 - d.flow_d1).std() / 2 ** .5, 4))
    rob = d[d.aa > 5]
    for v in ("flow", "curv_sd_late", "flow_late", "flow_k20", "flow_forman", "hop", "hop_raw", "purity_last", "kept"):
        for nm, q, c in [(f, rob[rob.family == f], ["clean"]) for f in ("WRN-28-10", "WRN-34-10")] + [("both", rob, ["clean"]), ("both +extra", rob, ["clean", "extra"]), ("both +silu", rob, ["clean", "silu"]), ("both incl Standard", d, ["clean"])]:
            r = partial(q, v, c); print(f"{v:13s} {nm:18s} n {r['n']:2d} rho {r['rho']:+.2f} p {r['p']:.4f}")
