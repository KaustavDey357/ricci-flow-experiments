"""Validation figures and verdicts from final_scores.csv / final_steps.csv (made by summarize.py)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
H = Path(__file__).parent; T, P = pd.read_csv(H/"final_scores.csv"), pd.read_csv(H/"final_steps.csv")
T, P = T[T.part == "val"], P[P.part == "val"]
N = dict(untrained="Untrained", ce="Classification", reg="Regression", ae="Autoencoder", simclr="SimCLR", vicreg="VICReg", mix75="Mix, 75% classification",
         mix50="Mix, 50%", mix25="Mix, 25%", ce_randlab="Classification, random labels", simclr_randpair="SimCLR, random pairs")
INK, MUT, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})
fig, ax = plt.subplots(figsize=(8, 4.6)); u = T[T.setting == "untrained"].main
ax.axvspan(u.min(), u.max(), color="#e4e3df", lw=0, label="Range of the 3 untrained networks"); ax.axvline(0, color=MUT, lw=1)
for i, s in enumerate(N):
    t = T[T.setting == s]
    ax.scatter(t.main, [i]*len(t), s=60, color="#2a78d6", edgecolor=SURF, lw=1.5, zorder=3, label="Score, one dot per seed" if i == 0 else None)
    ax.scatter(t.shuffled, [i+.25]*len(t), s=36, marker="D", facecolor=SURF, edgecolor=MUT, lw=1.2, zorder=3, label="Same, layers out of order" if i == 0 else None)
ax.set_yticks(range(len(N)), N.values()); ax.invert_yaxis(); ax.set_xlabel("Flow score (negative = Ricci-like)"); ax.tick_params(length=0)
ax.set_title("Classification and the autoencoder leave the strongest Ricci-like flow", loc="left", fontsize=11)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e4e3df", lw=.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.4, -.13), ncol=3)
fig.tight_layout(); fig.savefig(H/"figures/12_flow_scores.png", dpi=200); plt.close(fig)
M = P.pivot_table(index="setting", columns="step", values="unique").reindex(N)
cm = LinearSegmentedColormap.from_list("d", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a08f", "#c0392b"])
fig, ax = plt.subplots(figsize=(8, 4.6)); ax.pcolormesh(M.values, cmap=cm, vmin=-.5, vmax=.5, edgecolor=SURF, lw=2)
for i in range(len(M)):
    for j in range(8): v = M.values[i, j]; ax.text(j+.5, i+.5, f"{v:+.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > .33 else INK)
ax.set_xticks(np.arange(8)+.5, [f"Block {i}" for i in range(1, 9)]); ax.set_yticks(np.arange(len(M))+.5, N.values()); ax.invert_yaxis(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("Where the flow happens (mean of 3 seeds; blue = Ricci-like)", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(H/"figures/12_flow_by_block.png", dpi=200); plt.close(fig)
# fixed rule: all seeds on the same side of zero and gap larger than the untrained spread
spread = u.max()-u.min(); m = T.groupby("setting").main.mean(); print("untrained spread %.3f" % spread)
for a, b in [("ce","untrained"),("ce","ce_randlab"),("simclr","untrained"),("simclr","simclr_randpair"),("vicreg","untrained"),("ae","untrained"),("reg","untrained"),("ce","simclr"),("ce","ae"),("ce","reg"),("simclr","vicreg")]:
    x = T[T.setting == a].set_index("seed").main - T[T.setting == b].set_index("seed").main
    print(f"{a:7s} vs {b:16s} gap {x.mean():+.3f} per seed {x.round(3).tolist()} supported {bool((np.sign(x)==np.sign(x.iloc[0])).all() and abs(x.mean())>spread)}")
Q = P[P.setting.isin(["untrained","ce","reg","ae","simclr","vicreg"])].pivot_table(index=["setting","seed"], columns="step", values="unique")
D = np.linalg.norm(Q.values[:, None]-Q.values[None], axis=-1); np.fill_diagonal(D, 9); n = [i[0] for i in Q.index]
print("exploratory: nearest other network has same loss:", sum(n[i] == n[j] for i, j in enumerate(D.argmin(1))), "of", len(n), [(n[i], n[j]) for i, j in enumerate(D.argmin(1)) if n[i] != n[j]])
