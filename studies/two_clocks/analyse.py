"""Applies the rules fixed in ml_pipeline/PIPELINE.md to the 24 final runs."""
import json; from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, t as tdist
H = Path(__file__).resolve().parent; R = H / "results/final"; CFG = ["resnet", "plain", "vit", "resnet_random", "vit_random", "resnet_lrlow", "resnet_lrhigh", "resnet_constant"]
pd.set_option("display.width", 250, "display.max_columns", 40)
ci = lambda v: tdist.ppf(.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))


def match(S, steps, start=1):
    """S: layer x checkpoint similarity to the last layer's checkpoints. Best checkpoint per layer (the final layer itself left out)."""
    i = S[:-1, start:].argmax(1) + start; r = spearmanr(np.arange(len(i)), i)[0] if len(set(i)) > 1 else 0.0
    return i, r, np.mean((i > start) & (i < S.shape[1] - 1))


def load(c, s):
    z = np.load(R / c / f"seed{s}/maps.npz"); L, T = int(z["n_layers"]), int(z["n_ckpt"])
    return {k: z[k].reshape(L, T, L, T) for k in ("cka", "cka_within", "curv_dist")}, L, T


if __name__ == "__main__":
    acc, fl = [], []
    for c in CFG:
        for s in range(3):
            d = json.loads((R / c / f"seed{s}/done.json").read_text()); acc.append(dict(cfg=c, seed=s, train=d["log"][-1]["train_acc"], val=d["log"][-1]["val_acc"]))
            f = pd.read_csv(R / c / f"seed{s}/flow.csv"); f["cfg"], f["seed"] = c, s; fl.append(f)
    print(pd.DataFrame(acc).groupby("cfg")[["train", "val"]].agg(["mean", "std"]).round(2).loc[CFG])
    fl = pd.concat(fl); print("error rows", "error" in fl and fl["error"].notna().sum(), "NaN", fl[["edge_excess", "excess", "beyond_class_excess"]].isna().sum().to_dict())
    for m in ("edge_excess", "edge_excess_rev", "excess", "excess_rev", "fwd", "beyond_class_excess", "kept"):
        g = fl.groupby(["k", "clock", "cfg", "seed"])[m].mean().unstack("seed"); g["mean"], g["ci"] = g[[0, 1, 2]].mean(1), g[[0, 1, 2]].apply(lambda r: ci(r.values), axis=1)
        print("\n==", m); print(g.unstack("clock")[["mean", "ci"]].round(2).to_string())
    print("\nby phase, training clock, k=50"); q = fl[(fl.clock == "training") & (fl.k == 50)].copy(); q["phase"] = pd.cut(q.step, [-1, 9, 99, 999, 1e6], labels=["0-9", "10-99", "100-999", "1000+"])
    print(q.groupby(["cfg", "phase"], observed=True)[["edge_excess", "edge_excess_rev", "beyond_class_excess"]].mean().round(2).unstack("phase").to_string())
    print("\n== map: layer l of the final network against the last layer at every checkpoint"); rows = []
    for c in CFG:
        for s in range(3):
            M, L, T = load(c, s); steps = json.loads((R / c / f"seed{s}/done.json").read_text())["steps"]
            for n in M:
                S = M[n][:, -1, -1, :] * (-1 if n == "curv_dist" else 1); i, r, inn = match(S, steps)
                rows.append(dict(cfg=c, seed=s, map=n, rho=r, interior=inn, best_steps=[steps[j] for j in i], best=np.round(np.abs(S[:-1].max(1)), 2).tolist(), final=np.round(np.abs(S[:-1, -1]), 2).tolist()))
    m = pd.DataFrame(rows); m.to_json(H / "results/map_matches.json", orient="records")
    for n in ("cka", "cka_within", "curv_dist"): print(n); print(m[m["map"] == n].drop(columns="map").to_string(index=False, max_colwidth=90))
