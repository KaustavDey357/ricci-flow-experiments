"""Relate the change of Ricci flow on old tasks to forgetting (validation images, seeds 0-2).
Unit: one old task (T1-T4) at the end of one run, compared with its state right after it was learned."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

D = Path(__file__).resolve().parent
ORDER = ["finetune", "ewc", "si", "lwf", "agem", "er", "joint"]
nm = lambda v: float(np.nanmean(np.array(v, float)))


def load():
    rows, stages = [], []
    for f in sorted((D / "results/final").glob("*/*/seed*.json")):
        r = json.loads(f.read_text()); a = r["args"]
        V, P = np.array(r["val_acc"]), np.array(r["probe_acc"])
        q = {(x["stage"], x["task"]): x for x in r["flow"]}
        for t in range(1, 6):
            snap = q[(t, t)]
            for s in range(0, 6):
                x = q[(s, t)]
                row = dict(dataset=a["dataset"], method=a["method"], seed=a["seed"], task=t, stage=s, acc=V[s, t - 1], probe=P[s, t - 1],
                           forget=V[t, t - 1] - V[s, t - 1], probe_forget=P[t, t - 1] - P[s, t - 1],
                           coef=nm(x["k50"]["coef"]["approx_orc"]), coef_forman=nm(x["k50"]["coef"]["aug_forman"]),
                           coef_change=nm(np.abs(np.array(x["k50"]["coef"]["approx_orc"], float) - np.array(snap["k50"]["coef"]["approx_orc"], float))))
                if s >= t:
                    for k in ("k50", "k15"):
                        d = x[k]["drift"]
                        for kd in ("approx_orc", "aug_forman"):
                            row[f"drift_{k}_{kd}"] = (nm(d["eta"]) + nm(d[kd][1:])) / 2
                        row[f"eta_{k}"], row[f"curv_{k}"] = nm(d["eta"]), nm(d["approx_orc"][1:])
                    row["cka_change"] = 1 - nm(x["cka"][1:])
                stages.append(row)
    return pd.DataFrame(stages)


def partial(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]


def boot(u, fn, n=2000):
    """95% interval, resampling whole runs (method x seed) because tasks within a run are related."""
    rng = np.random.default_rng(0); g = [v for _, v in u.groupby(["method", "seed"])]
    s = [fn(pd.concat([g[i] for i in rng.integers(len(g), size=len(g))])) for _ in range(n)]
    return np.nanpercentile(s, [2.5, 97.5])


if __name__ == "__main__":
    S = load(); S.to_csv(D / "results/units.csv", index=False)
    E = S[(S.stage == 5) & (S.task < 5)]
    M = "drift_k50_approx_orc"
    print("runs", S.groupby("dataset").apply(lambda d: d.groupby(["method", "seed"]).ngroups).to_dict(), "nan", E[[M, "cka_change", "coef_change"]].isna().sum().to_dict())
    fin = S[S.stage == 5].groupby(["dataset", "method", "seed"]).acc.mean().rename("avg_acc")
    per = E.groupby(["dataset", "method", "seed"])[["forget", "probe_forget", M, "eta_k50", "curv_k50", "coef_change", "cka_change"]].mean().join(fin)
    for ds in ("mnist", "fmnist", "cifar10"):
        t = per.loc[ds].groupby("method").agg(["mean", "std"]).loc[ORDER]
        print("\n" + ds); print(t.round(3).to_string())
    print("\nSpearman with head forgetting over old tasks")
    for ds in ("mnist", "fmnist", "cifar10"):
        for lab, u in (("all 7 methods", E[E.dataset == ds]), ("without joint", E[(E.dataset == ds) & (E.method != "joint")])):
            print(ds, lab, len(u))
            for y in ("forget", "probe_forget"):
                for m in (M, "drift_k50_aug_forman", "drift_k15_approx_orc", "coef_change", "cka_change"):
                    f = lambda v: spearmanr(v[m], v[y])[0]
                    lo, hi = boot(u, f); print(f"   {y:13}{m:24} {f(u):+.2f} [{lo:+.2f}, {hi:+.2f}]")
                f = lambda v: partial(v[M], v[y], v["cka_change"]); lo, hi = boot(u, f); print(f"   {y:13}drift given CKA           {f(u):+.2f} [{lo:+.2f}, {hi:+.2f}]")
                f = lambda v: partial(v["cka_change"], v[y], v[M]); lo, hi = boot(u, f); print(f"   {y:13}CKA given drift           {f(u):+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("\nmethod-level Spearman (7 method means)")
    for ds in ("mnist", "fmnist", "cifar10"):
        m = per.loc[ds].groupby("method").mean(); print(ds, {c: round(spearmanr(m[c], m.forget)[0], 2) for c in (M, "coef_change", "cka_change")})
    print("\nmean layer coefficient on old+current tasks by stage")
    print(S[S.stage >= S.task].groupby(["dataset", "method", "stage"]).coef.mean().unstack().round(3).to_string())
    print("before training", S[S.stage == 0].groupby("dataset").coef.mean().round(3).to_dict(), "just learned", S[S.stage == S.task].groupby("dataset").coef.mean().round(3).to_dict())
    print("\ndrift by tasks since learning"); S["age"] = S.stage - S.task
    print(S[S.age > 0].groupby(["dataset", "method", "age"])[M].mean().unstack().round(2).to_string())
