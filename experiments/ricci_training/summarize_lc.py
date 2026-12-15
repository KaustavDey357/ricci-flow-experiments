"""Learning-curve summary: held-out test accuracy vs training-set size (mean ± std over seeds),
paired difference to CE (same seed = same training subset), and a plot.

usage: summarize_lc.py [out_dir]
"""
import collections, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", os.environ.get("RUN", "ricci_training_lc"))  # RUN=ricci_training_bal for the balanced rerun
OUT = sys.argv[1] if len(sys.argv) > 1 else RES
DATASETS = ["circles", "4circles", "cylinders", "tori", "mnist17"]

ARMS = [("ce_d8", "CE"), ("ceRL_lam0.01_", "CE + 0.01·Ricci(label)"), ("ceRL_lam0.1_", "CE + 0.1·Ricci(label)"),
        ("ceRL_lam1.0_", "CE + 1·Ricci(label)"), ("ricciL_", "Ricci(label) only, probe"),
        ("ceRS_lam0.1_", "Idea 1: CE + sched. Ricci 0.1"), ("ceRS_lam1.0_", "Idea 1: CE + sched. Ricci 1"),
        ("ceRL_lam0.5_", "CE + 0.5·Ricci(label)"), ("ceRS_lam0.5_", "Idea 1: CE + sched. Ricci 0.5"),
        ("ceB_lam0.5_", "Idea 2: CE + 0.5·bridge"), ("ceB_lam0.1_", "Idea 2: CE + 0.1·bridge"), ("ceB_lam1.0_", "Idea 2: CE + 1·bridge")]

acc = collections.defaultdict(dict)  # (ds, n, arm) -> {seed: acc}
for f in glob.glob(os.path.join(RES, "*", "n*", "*", "seed*.json")):
    ds, n, tag, seed = f.split(os.sep)[-4:]
    n = int(n[1:]); seed = int(seed[4:-5])
    arm = next((lbl for pre, lbl in ARMS if tag.startswith(pre)), None)
    if arm is None:
        continue
    r = json.load(open(f))
    acc[(ds, n, arm)][seed] = r["head_acc"] if r["head_acc"] is not None else r["probe_acc_last"]

ARMS = [(p, l) for p, l in ARMS if any(k[2] == l for k in acc)]

# Holm correction over every (dataset, size, arm) comparison with CE
pvals = {}
for (ds, n, lbl), d in acc.items():
    common = sorted(set(d) & set(acc.get((ds, n, "CE"), {})))
    if lbl != "CE" and len(common) >= 5:
        diff = np.array([d[s] - acc[(ds, n, "CE")][s] for s in common])
        pvals[(ds, n, lbl)] = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
holm, run = {}, 0.0
for r, (key, pv) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
    run = max(run, min(1.0, pv * (len(pvals) - r)))
    holm[key] = run

lines = ["Held-out test accuracy (%) vs training-set size; mean ± std over seeds. "
         "Δ = paired mean difference to CE (same seeds, same subsets); * = Wilcoxon p < 0.05 uncorrected, ** = also p < 0.05 after Holm correction "
         f"over all {len(pvals)} comparisons.\n"]
fig, axes = plt.subplots(1, len(DATASETS), figsize=(4 * len(DATASETS), 3.6), sharey=False)
for ax, ds in zip(axes, DATASETS):
    sizes = sorted({n for (d, n, _) in acc if d == ds})
    if not sizes:
        continue
    lines.append(f"\n### {ds}\n")
    lines.append("| arm | " + " | ".join(f"n={n}" for n in sizes) + " |")
    lines.append("|---|" + "---|" * len(sizes))
    for _, lbl in ARMS:
        cells, means, stds = [], [], []
        for n in sizes:
            d = acc.get((ds, n, lbl), {})
            base = acc.get((ds, n, "CE"), {})
            if not d:
                cells.append("–"); means.append(np.nan); stds.append(np.nan); continue
            v = np.array(list(d.values()))
            cell = f"{v.mean():.1f} ± {v.std():.1f} ({len(v)})"
            common = sorted(set(d) & set(base))
            if lbl != "CE" and len(common) >= 5:
                diff = np.array([d[s] - base[s] for s in common])
                star = "**" if holm[(ds, n, lbl)] < 0.05 else "*" if pvals[(ds, n, lbl)] < 0.05 else ""
                cell += f", Δ {diff.mean():+.1f}{star}"
            cells.append(cell); means.append(v.mean()); stds.append(v.std())
        lines.append(f"| {lbl} | " + " | ".join(cells) + " |")
        m, s = np.array(means), np.array(stds)
        ax.plot(sizes, m, marker="o", label=lbl, ls="--" if "only" in lbl else "-")
        ax.fill_between(sizes, m - s, m + s, alpha=0.12)
    ax.set_xscale("log", base=2); ax.set_title(ds); ax.set_xlabel("training points")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("test accuracy (%)")
axes[-1].legend(fontsize=7, loc="lower right")
lines.append("\n### Pooled: mean Δ to CE per seed, averaged over datasets (one test per method)\n")
lines.append("| arm | n ≤ 64 | n > 64 |\n|---|---|---|")
for _, lbl in ARMS:
    if lbl == "CE":
        continue
    cells = []
    for keep in (lambda n: n <= 64, lambda n: n > 64):
        by_seed = collections.defaultdict(list)
        for (ds, n, l), d in acc.items():
            if l == lbl and keep(n):
                for s in set(d) & set(acc.get((ds, n, "CE"), {})):
                    by_seed[s].append(d[s] - acc[(ds, n, "CE")][s])
        v = np.array([np.mean(x) for x in by_seed.values()])
        cells.append(f"{v.mean():+.2f} (p = {wilcoxon(v).pvalue:.3f})" if len(v) >= 5 else "–")
    lines.append(f"| {lbl} | " + " | ".join(cells) + " |")
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "learning_curve.png"), dpi=200)
text = "\n".join(lines)
open(os.path.join(OUT, "learning_curve.md"), "w").write(text)
print(text)
