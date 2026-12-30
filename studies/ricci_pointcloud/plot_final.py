"""Gate C figure: Chamfer change against the no-layer network, per seed, on validation shapes. Also input baseline and seed noise."""
import sys; sys.path.insert(0, "ml_pipeline")
import json, numpy as np, guard, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = [("uniform", "Ordinary smoothing"), ("ricci", "Ricci layer"), ("flipped", "Anti-Ricci"), ("shuffled", "Shuffled curvature"), ("random", "Random move")]
f, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (t, L, name) in zip(axs, (("denoise", ("0.01", "0.02", "0.03"), "Removing noise"), ("complete", ("0.25", "0.5"), "Filling in missing parts"))):
    g = lambda a, s, k="cd": np.mean([np.mean(json.load(open(f"results/final/{t}_{a}_seed{s}.json"))["val"][l][k]) for l in L])
    none = np.array([g("none", s) for s in range(3)]); print(t, "input", round(1e3*g("none", 0, "cd_input"), 2), "none per seed", (none*1e3).round(2), "seed spread %", round(100*none.std(ddof=1)/none.mean(), 2))
    for i, (a, lab) in enumerate(A):
        d = 100*(np.array([g(a, s) for s in range(3)])/none-1); print("  ", a, d.round(2), "mean", d.mean().round(2))
        c = "#2563eb" if a == "ricci" else "#8a8f98"; ax.scatter(d, [i]*3, color=c, s=34, alpha=.75, lw=0); ax.plot([d.mean()]*2, [i-.25, i+.25], color=c, lw=2.5)
    ax.axvline(0, color="#333", lw=1); ax.set_yticks(range(5), [l for _, l in A]); ax.invert_yaxis(); ax.set_xlim(-2, 2); ax.set_title(name); ax.set_xlabel("Error change vs no layer (%), lower is better"); ax.spines[["top", "right"]].set_visible(False)
f.tight_layout(); guard.fig(12, "validation", f, "Change in Chamfer distance against the same network without a layer, on validation shapes. Dots are the 3 seeds, bars their mean. The Ricci layer sits on zero for both tasks, so it changes almost nothing.")
