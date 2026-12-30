"""Step 12 figures, validation images, 3 final seeds. Run in WSL from any folder."""
import json, sys
from pathlib import Path
from statistics import mean
STATE = Path(__file__).parent; ROOT = STATE.parent
sys.path.insert(0, str(STATE))
import guard
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919", "figure.dpi": 200})
OURS, THEIRS = ROOT / "results/final", ROOT.parent / "cl_ricci_tracking/results/final"
ROWS = [("joint", "Joint training (upper line)"), ("lwf", "LwF"), ("feat_new", "Keep features, new images"), ("feat_mem", "Keep features, stored images"), ("er", "Replay"),
        ("lengths_mem", "Edge lengths only, stored images"), ("ricci_mem", "Ricci flow, stored images"), ("rel_mem", "Keep all distances, stored images"), ("ewc", "EWC"),
        ("lengths_new", "Edge lengths only, new images"), ("si", "SI"), ("ricci_new", "Ricci flow, new images"), ("rel_new", "Keep all distances, new images"), ("finetune", "Plain fine-tuning (lower line)")]
DS = [("fmnist", "Fashion-MNIST"), ("mnist", "MNIST"), ("cifar10", "CIFAR-10")]
def runs(ds, m):
    for root in (OURS, THEIRS):
        for d in (root / ds).iterdir():
            if d.name == m or d.name.startswith(m + "_s"):
                return [json.loads((d / f"seed{s}.json").read_text()) for s in (0, 1, 2)]
fig, ax = plt.subplots(1, 3, figsize=(13, 5.4), sharey=True)
for a, (ds, title) in zip(ax, DS):
    for i, (m, _) in enumerate(ROWS):
        v = [r["avg_acc"] for r in runs(ds, m)]; c = "#257de0" if m.startswith("ricci") else "#9c9c9c"
        a.hlines(i, min(v), max(v), color=c, lw=2, alpha=.45)
        a.scatter(v, [i] * 3, s=26, color=c, edgecolor="white", lw=.8, zorder=3)
        a.scatter([mean(v)], [i], marker="|", s=190, color=c, lw=2.6, zorder=4)
        a.text(101.5, i, f"{mean(v):.0f}", va="center", fontsize=9, color="#191919" if m.startswith("ricci") else "#666666")
    a.axvline(50, color="#c2c2c2", lw=1); a.set_xlim(46, 100.5); a.set_title(title, loc="left", fontsize=11, pad=6); a.set_xlabel("average accuracy after task 5 (%)"); a.grid(axis="x", color="#e7e7e7", lw=.7); a.set_axisbelow(True)
    a.tick_params(length=0)
ax[0].set_yticks(range(len(ROWS)), [n for _, n in ROWS]); ax[0].invert_yaxis()
fig.suptitle("Keeping the Ricci flow helps most with stored images, but stays well below LwF", x=.01, ha="left", fontsize=13)
fig.text(.01, .925, "Dots: 3 seeds. Vertical bar and number at right: mean. Blue: Ricci flow.", color="#666666", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(ROOT / "results/accuracy.png", bbox_inches="tight")
guard.fig(12, "accuracy", fig, "Average accuracy over five tasks on validation images, three seeds each. Ricci preservation on new-task images matches plain fine-tuning on the two MNIST sets and is 8 points better on CIFAR-10. With stored images it helps more but is unstable, and the version without curvature does as well.", STATE)

drift = json.loads((ROOT / "results/drift.json").read_text())
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
kinds = [("finetune", "Plain fine-tuning", "#257de0", "o"), ("ricci_new", "Ricci flow, new images", "#f47230", "s"), ("feat_new", "Keep features, new images", "#00b894", "^")]
for a, key, title in ((ax[0], "val_acc", "Old task's own output layer"), (ax[1], "probe_acc", "Fresh linear classifier on the same features")):
    for m, label, c, mk in kinds:
        xs, ys = [], []
        for k, d in drift.items():
            ds, name, seed = k.split("/")
            if name == m or name.startswith(m + "_s"):
                r = json.loads((OURS / ds / name / f"{seed}.json").read_text()); xs.append(d["curvature"]); ys.append(mean(r[key][-1][:4]))
        a.scatter(xs, ys, s=52, color=c, marker=mk, edgecolor="white", lw=1, label=label)
    a.set_xscale("log"); a.set_title(title, loc="left", fontsize=11); a.set_xlabel("change of old tasks' curvature (log scale)"); a.grid(color="#e7e7e7", lw=.7); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_ylabel("accuracy on tasks 1 to 4 (%)"); ax[1].legend(frameon=False, loc="lower right", fontsize=9, labelcolor="#191919")
fig.suptitle("The Ricci flow can be kept and the old tasks still forgotten", x=.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(ROOT / "results/flow_kept.png", bbox_inches="tight")
guard.fig(12, "flow_kept", fig, "Each mark is one run (3 benchmarks x 3 seeds). Where Ricci preservation kept the curvature far better than fine-tuning, accuracy through the old output layers still fell, while a fresh classifier on the same features did much better.", STATE)
