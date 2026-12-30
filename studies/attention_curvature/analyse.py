"""All result tables and figures. Main numbers come from the confirming (test) texts. Negative = Ricci-like."""
import os, warnings
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from flow_stats import load_split, boot
warnings.filterwarnings("ignore", category=RuntimeWarning)
TRAINED = ["gpt2"] + [f"pythia-s{s}-143000" for s in (1, 2, 3)]
MODELS = TRAINED + [f"pythia-s{s}-{t}" for t in (4000, 0) for s in (1, 2, 3)] + ["deit-tiny", "deit-small"] + [f"deit-untrained-{s}" for s in (1, 2, 3)]
NAME = {"gpt2": "GPT-2", "deit-tiny": "DeiT tiny", "deit-small": "DeiT small"}
for s in (1, 2, 3):
    NAME[f"deit-untrained-{s}"] = f"DeiT small, random weights {s}"
    for t, w in ((143000, "trained"), (4000, "early"), (0, "untrained")): NAME[f"pythia-s{s}-{t}"] = f"Pythia seed {s}, {w}"
INK, INK2, GRID, BASE, C = "#191919", "#666666", "#e7e7e7", "#c2c2c2", ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
FIG = "ml_pipeline/figures"; os.makedirs(FIG, exist_ok=True); lines = []
say = lambda *a: (print(*a), lines.append(" ".join(map(str, a))))
f3 = lambda b: f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]"
D = {m: load_split(m, "test", m.startswith("deit")) for m in MODELS}; V = {m: load_split(m, "validation", m.startswith("deit")) for m in MODELS}
tm = lambda m, k, S=D: np.nanmean(S[m][k], 1)                                    # one number per text: mean over layers

say("## Primary number (distance, gap and averaged-state distance controlled), mean over layers, 95% interval over texts\n")
say("| Model | texts | attention curvature | shuffled | matched noise | minus noise | minus shuffled | other text | position added | raw states | kNN curvature |\n|" + "---|" * 11)
ok = {}
for m in MODELS:
    r, s, n = tm(m, "real.primary"), tm(m, "shuffled.primary"), tm(m, "noise.primary"); a, b, c = boot(r), boot(r - n), boot(r - s)
    ok[m] = a[2] < 0 and b[2] < 0 and c[2] < 0
    say(f"| {NAME[m]} | {len(r)} | {f3(a)} | {f3(boot(s))} | {f3(boot(n))} | {f3(b)} | {f3(c)} | " + " | ".join(f3(boot(tm(m, k + (".primary" if "." not in k else "")))) for k in ("othertext", "real.pos", "rawstates", "knn")) + " |")
say("\nFlow rule met:", {NAME[m]: bool(ok[m]) for m in TRAINED}, "-> SUPPORTED" if all(ok[m] for m in TRAINED) else "-> NOT SUPPORTED")
say("\n## Weaker versions (real minus matched noise)\n\n| Model | no controls | distance and gap controlled | same, shuffled | averaged-state distance alone (no transport), raw value |\n|---|---|---|---|---|")
for m in MODELS: say(f"| {NAME[m]} | {f3(boot(tm(m, 'real.raw') - tm(m, 'noise.raw')))} | {f3(boot(tm(m, 'real.dist') - tm(m, 'noise.dist')))} | {f3(boot(tm(m, 'shuffled.dist')))} | {f3(boot(tm(m, 'average.dist')))} |")
say("\n## Primary number minus noise, by layer\n")
for m in MODELS: say(f"{NAME[m]:26s}", np.nanmean(D[m]["real.primary"] - D[m]["noise.primary"], 0).round(2).tolist())
say("\n## Exploring half (validation), primary minus noise: does it repeat?\n")
for m in MODELS: say(f"{NAME[m]:26s}", f3(boot(tm(m, "real.primary", V) - tm(m, "noise.primary", V))))

say("\n## Heads\n")
H = {}
for m in MODELS:
    h = lambda S: np.nanmean(S[m]["head"], 0) - np.nanmean(S[m]["head_noise"], 0); a, b = h(V), h(D)
    say(f"{NAME[m]:26s} head strength, exploring vs confirming texts: Spearman {spearmanr(a.ravel(), b.ravel())[0]:.2f}; range {b.min():+.2f} to {b.max():+.2f}; heads negative {np.mean(b < 0):.0%}")
roles = ["induction", "previous-token", "duplicate-token"]
for m in TRAINED:
    if not os.path.exists(f"results/heads/{m}.npz"): continue
    z = H[m] = dict(np.load(f"results/heads/{m}.npz")); z["cost"] = z["single"] - z["base"].mean(); fl = z["flow"].ravel(); L, N = z["flow"].shape
    say(f"\n{NAME[m]}: baseline loss {z['base'].mean():.3f}; loss increase: " + "; ".join(f"{k} {f3(boot(z[k] - z['base']))}" for k in ("top", "bottom")) + f"; top minus bottom {f3(boot(z['top'] - z['bottom']))}")
    for k, w in (("top", "rand"), ("top", "top_matched"), ("bottom", "rand"), ("bottom", "bottom_matched")):
        q = z[w].mean(1); say(f"  {k} set hurts more than {np.mean(z[k].mean() > q):.0%} of {w} sets (mean increase of those {q.mean() - z['base'].mean():+.3f}, range {q.min() - z['base'].mean():+.3f} to {q.max() - z['base'].mean():+.3f})")
    say(f"  single heads: flow number vs loss cost Spearman {spearmanr(fl, z['cost'].ravel())[0]:+.2f} (negative = stronger flow costs more); layer vs flow number {spearmanr(np.repeat(np.arange(L), N), fl)[0]:+.2f}")
    say(f"  layers of top heads {np.bincount(z['top_idx'] // N, minlength=L).tolist()}, of bottom heads {np.bincount(z['bottom_idx'] // N, minlength=L).tolist()}")
    pct = np.argsort(np.argsort(fl)).reshape(L, N) / (fl.size - 1)
    for i, k in enumerate(roles):
        x = z["roles"][i]; t = np.argsort(x.ravel())[::-1][:5]
        say(f"  {k}: score vs flow number Spearman {spearmanr(x.ravel(), fl)[0]:+.2f}; top 5 heads " + ", ".join(f"{j // N}.{j % N} (score {x.ravel()[j]:.2f}, flow rank {pct.ravel()[j]:.0%})" for j in t))
head_ok = {m: z["top"].mean() > z["bottom"].mean() and np.mean(z["top"].mean() > z["rand"].mean(1)) > .95 for m, z in H.items()}
say("\nHead rule met:", {NAME[m]: bool(v) for m, v in head_ok.items()}, "-> SUPPORTED" if len(head_ok) == 4 and all(head_ok.values()) else "-> NOT SUPPORTED")

say("\n## Token diversity by layer (few layers, descriptive only)\n\nSpearman over layers of mean curvature with the change in log effective rank, and with the change in mean cosine similarity")
for m in MODELS:
    k = D[m]["kappa"].mean((0, 2)); dv = D[m]["diversity"].mean(0); r, c = np.diff(np.log(dv[:, 0])), np.diff(dv[:, 1])
    say(f"{NAME[m]:26s} rank {spearmanr(k, r)[0]:+.2f} (without last step {spearmanr(k[:-1], r[:-1])[0]:+.2f}), cosine {spearmanr(k, c)[0]:+.2f} (without last step {spearmanr(k[:-1], c[:-1])[0]:+.2f}); curvature first/last {k[0]:.2f}/{k[-1]:.2f}; effective rank {dv[0, 0]:.0f} -> {dv[-2, 0]:.0f}, after final norm {dv[-1, 0]:.0f}")

fig, ax = plt.subplots(figsize=(8, 5.2)); y = np.arange(len(MODELS))[::-1]
for j, (k, lab) in enumerate((("real", "Attention curvature"), ("shuffled", "Shuffled attention"), ("noise", "Random-noise update"))):
    b = np.array([boot(tm(m, k + ".primary")) for m in MODELS]); yy = y + .22 * (1 - j)
    ax.hlines(yy, b[:, 1], b[:, 2], color=C[j], lw=2); ax.plot(b[:, 0], yy, "osD"[j], color=C[j], ms=7, mec="white", mew=1, label=lab)
ax.axvline(0, color=INK2, lw=1); ax.set_yticks(y, [NAME[m] for m in MODELS]); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.set_xlabel("Correlation of curvature with distance change, controls removed (negative = Ricci-like)"); ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-.02, 1.0))
fig.savefig(f"{FIG}/12_flow_test.png", dpi=200, bbox_inches="tight"); plt.close(fig)

if H:
    fig, axs = plt.subplots(1, len(H), figsize=(10, 3.6), squeeze=False)
    for ax, (m, z) in zip(axs[0], H.items()):
        b = z["base"].mean()
        for x, k in enumerate(("rand", "top_matched")):
            q = z[k].mean(1) - b; ax.plot(x + np.random.default_rng(0).uniform(-.18, .18, len(q)), q, "o", color=BASE, ms=3.5, mew=0)
        for x, k, c in ((2, "top", C[0]), (3, "bottom", C[1])):
            v = boot(z[k] - z["base"]); ax.vlines(x, v[1], v[2], color=c, lw=2); ax.plot(x, v[0], "o", color=c, ms=8, mec="white"); ax.annotate(f"{v[0]:.2f}", (x, v[2]), (0, 4), textcoords="offset points", ha="center", color=INK)
        ax.set_xticks(range(4), ["random", "random,\nsame layers", "strongest\nflow", "weakest\nflow"], fontsize=6.5); ax.set_xlim(-.5, 3.5); ax.set_ylim(0); ax.set_title(NAME[m], fontsize=10); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    axs[0][0].set_ylabel("Loss increase after removing 10% of heads"); fig.tight_layout(); fig.savefig(f"{FIG}/12_head_removal.png", dpi=200, bbox_inches="tight"); plt.close(fig)
open("results/summary.md", "w").write("\n".join(lines) + "\n")
