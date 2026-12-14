"""
Summarize sweep results into the paper's tables and figures.

python experiments/summarize.py [--results results] [--curv Approx-Ollivier-Ricci]

Writes to <results>/summary/:
  local_table.csv              Sec. 4.1: mean local Ricci coefficient +- std over seeds, share of negative points
  local_table.md               the same as a readable table (one column per dataset)
  layer_<dataset>_<model>.png  Sec. 4.4: layer Ricci coefficients per depth
  community_<dataset>.png      Sec. 4.2: modularity / normalized cut / curvature gap across layers
  pairs_<dataset>_<run>.png    per-class-pair curvature in the first and last hidden layer (multiclass)
  overfit_<dataset>_<model>.png  Sec. 4.3: accuracies and mean local coefficient during training
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_runs(results, mode):
    runs = defaultdict(list)     # (dataset, run_name) -> list of dicts
    for path in glob.glob(os.path.join(results, mode, "*", "*", "seed*.npz")):
        dataset, run_name = path.replace("\\", "/").split("/")[-3:-1]
        d = np.load(path)
        rec = {k: d[k] for k in d.files if k != "summary"}
        rec["summary"] = json.loads(str(d["summary"]))
        runs[(dataset, run_name)].append(rec)
    return runs


def readouts(rec):
    return sorted({k.split("__")[0] for k in rec if "__" in k})


def local_table(runs, curv):
    rows = []
    for (dataset, run_name), recs in sorted(runs.items()):
        for ro in readouts(recs[0]):
            key = f"{ro}__local__{curv}"
            if key not in recs[0]:
                continue
            means = [np.nanmean(r[key]) for r in recs]
            neg = [np.mean(r[key][~np.isnan(r[key])] < 0) for r in recs]
            s = [r["summary"] for r in recs]
            rows.append(dict(dataset=dataset, run=run_name, readout=ro, seeds=len(recs),
                             mean=np.mean(means), std=np.std(means), neg_share=np.mean(neg),
                             train_acc=np.mean([x["train_acc"] for x in s]),
                             test_acc=np.mean([x["test_acc"] for x in s]),
                             reached_99=np.mean([bool(x["reached_threshold"]) for x in s])))
    return pd.DataFrame(rows)


def write_markdown(df, path):
    if df.empty:
        return
    df = df.copy()
    df["cell"] = df.apply(lambda r: f"{r['mean']:.2f} ± {r['std']:.2f} ({100 * r['neg_share']:.1f}%)", axis=1)
    lines = []
    for (model_ro), sub in df.groupby(df["run"].str.split("_").str[0] + " / " + df["readout"]):
        pivot = sub.pivot(index="run", columns="dataset", values="cell")
        lines.append(f"### {model_ro}\n")
        lines.append("| run | " + " | ".join(pivot.columns) + " |")
        lines.append("| --- " * (len(pivot.columns) + 1) + "|")
        for run, row in pivot.iterrows():
            lines.append(f"| {run} | " + " | ".join(str(v) if isinstance(v, str) else "" for v in row) + " |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def plot_layer(runs, curv, out):
    by = defaultdict(dict)
    for (dataset, run_name), recs in runs.items():
        family = run_name.split("_")[0]
        for ro in readouts(recs[0]):
            key = f"{ro}__layer__{curv}"
            if key in recs[0] and ro in ("main", "cls"):
                by[(dataset, family)][run_name] = np.nanmean(np.stack([r[key] for r in recs]), axis=0)
    for (dataset, family), curves in by.items():
        plt.figure(figsize=(8, 3.5))
        for run_name, c in sorted(curves.items(), key=lambda kv: (len(kv[1]), kv[0])):
            plt.plot(np.arange(len(c)), c, marker="o", ms=3, label=run_name)
        plt.xlabel("Layer")
        plt.ylabel("Layer Ricci coef.")
        plt.title(f"{dataset} - {family}")
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"layer_{dataset}_{family}.png"), dpi=150)
        plt.close()


def plot_community(runs, out):
    by = defaultdict(dict)
    for (dataset, run_name), recs in runs.items():
        ro = "cls" if "cls__community__modularity" in recs[0] else "main"
        by[dataset][run_name] = {m: np.nanmean(np.stack([r[f"{ro}__community__{m}"] for r in recs]), axis=0)
                                 for m in ("modularity", "normalized_cut", "curvature_gap")}
    for dataset, runs_ in by.items():
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
        for run_name, ms in sorted(runs_.items()):
            for ax, (m, v) in zip(axes, ms.items()):
                ax.plot(np.arange(len(v)), v, marker="o", ms=2, label=run_name)
                ax.set_title(m.replace("_", " "))
                ax.set_xlabel("Layer")
        axes[0].legend(fontsize=6, ncol=2)
        fig.suptitle(dataset)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"community_{dataset}.png"), dpi=150)
        plt.close(fig)


def plot_pairs(runs, out):
    for (dataset, run_name), recs in runs.items():
        ro = "cls" if "cls__community__pair_curvature" in recs[0] else "main"
        P = np.nanmean(np.stack([r[f"{ro}__community__pair_curvature"] for r in recs]), axis=0)  # (L, K, K)
        if P.shape[1] <= 2:
            continue
        layers = [1, P.shape[0] - 2]          # first hidden layer and the last layer before the output
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        vmin, vmax = np.nanmin(P[layers]), np.nanmax(P[layers])
        for ax, l in zip(axes, layers):
            im = ax.imshow(P[l], vmin=vmin, vmax=vmax, cmap="viridis")
            ax.set_title(f"layer {l}")
            ax.set_xlabel("class")
            ax.set_ylabel("class")
        fig.colorbar(im, ax=axes, shrink=0.8, label="mean edge curvature")
        fig.suptitle(f"{dataset} - {run_name}: curvature of edges between classes")
        fig.savefig(os.path.join(out, f"pairs_{dataset}_{run_name}.png"), dpi=130)
        plt.close(fig)


def plot_overfit(runs, out):
    for (dataset, run_name), recs in runs.items():
        ep = recs[0]["epochs"]
        tr = np.mean([r["train_acc"] for r in recs], axis=0)
        te = np.mean([r["test_acc"] for r in recs], axis=0)
        loc = np.array([[np.nanmean(x) for x in r["local"]] for r in recs])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3))
        a1.plot(ep, tr, label="Train")
        a1.plot(ep, te, label="Test")
        a1.set_xlabel("Epochs")
        a1.set_ylabel("Accuracy")
        a1.legend()
        m, s = loc.mean(axis=0), loc.std(axis=0)
        a2.plot(ep, m)
        a2.fill_between(ep, m - s, m + s, alpha=0.2)
        a2.set_xlabel("Epochs")
        a2.set_ylabel("Avg. local Ricci coef.")
        fig.suptitle(f"{dataset} - {run_name} ({len(recs)} seeds)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"overfit_{dataset}_{run_name}.png"), dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    p.add_argument("--curv", default="Approx-Ollivier-Ricci")
    args = p.parse_args()
    out = os.path.join(args.results, "summary")
    os.makedirs(out, exist_ok=True)

    analyze = load_runs(args.results, "analyze")
    if analyze:
        df = local_table(analyze, args.curv)
        df.to_csv(os.path.join(out, "local_table.csv"), index=False)
        write_markdown(df, os.path.join(out, "local_table.md"))
        plot_layer(analyze, args.curv, out)
        plot_community(analyze, out)
        plot_pairs(analyze, out)
        print(df.to_string(index=False))
    overfit = load_runs(args.results, "overfit")
    if overfit:
        plot_overfit(overfit, out)
    print(f"Wrote summary to {out}")


if __name__ == "__main__":
    main()
