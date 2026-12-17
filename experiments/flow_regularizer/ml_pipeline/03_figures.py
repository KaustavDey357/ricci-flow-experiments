"""Step 12 figure: stage 1 results on validation images."""
import json, sys
from pathlib import Path
from statistics import mean
STATE = Path(__file__).parent; R = STATE.parent / "results"
sys.path.insert(0, str(STATE))
import guard
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180})
ARMS = [("ce", "Cross-entropy only", "#333333"), ("ricci", "Ricci target", "#257de0"), ("anti", "Anti-Ricci (sign flipped)", "#f47230"), ("random", "Shuffled curvature", "#00a27a"), ("keep", "No curvature", "#9a60b4")]
G = lambda st, k: [json.loads((R / f"final/{st}/{k}/seed{s}.json").read_text()) for s in (0, 1, 2)]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for a, st, t in ((ax[0], "noise40", "40% wrong labels"), (ax[1], "small10", "10% of the data")):
    for i, (k, n, c) in enumerate(ARMS):
        v = [r["val_acc"] for r in G(st, k)]
        a.scatter(v, [i] * 3, color=c, s=32, alpha=.75, edgecolor="white"); a.scatter([mean(v)], [i], marker="|", s=320, lw=2.5, color=c); a.annotate(f"{mean(v):.1f}", (mean(v), i - .28), ha="center", fontsize=9)
    a.set_yticks(range(5), [n for _, n, _ in ARMS]); a.set_ylim(4.5, -.6); a.set_title(t + ", end of training", loc="left", fontsize=11); a.set_xlabel("validation accuracy (%)"); a.grid(axis="x", color="#e7e7e7")
ax[1].set_yticklabels([])
for k, n, c in ARMS:
    h = [r["history"] for r in G("noise40", k)]
    ax[2].plot([q["step"] for q in h[0]], [mean(x[i]["val_acc"] for x in h) for i in range(len(h[0]))], color=c, lw=2, label=n)
ax[2].set_ylim(55, 84); ax[2].set_title("40% wrong labels, during training (mean of 3)", loc="left", fontsize=11); ax[2].set_xlabel("training step"); ax[2].set_ylabel("validation accuracy (%)"); ax[2].legend(frameon=False, fontsize=8, loc="lower right"); ax[2].grid(color="#e7e7e7")
fig.tight_layout()
guard.fig(12, "stage1", fig, "Dots are seeds, bars are means. With 40% wrong labels the Ricci target ends about 2 points higher on every seed, but its best point during training is no higher: it loses less accuracy late, when the network starts to memorise wrong labels. With 10% of the data it is slightly worse than cross-entropy.", STATE)
