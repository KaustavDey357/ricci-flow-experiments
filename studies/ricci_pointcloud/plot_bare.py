"""Figure from results/bare_flow.csv: change in Chamfer distance for a bare step, no training."""
import csv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = list(csv.DictReader(open("results/bare_flow.csv"))); shapes = ["sphere", "torus", "cube"]
arms = [("uniform", "Ordinary smoothing", "#8a8f98"), ("shuffled", "Shuffled curvature", "#c9a227"), ("ricci", "Ricci step", "#2563eb"), ("flipped", "Anti-Ricci", "#c2410c")]
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for a, s in zip(ax, shapes):
    for i, (arm, lab, col) in enumerate(arms):
        v = [next(float(r["cd_change_pct"]) for r in R if r["shape"] == s and r["arm"] == arm and float(r["noise"]) == n) for n in (.01, .02, .03)]
        a.bar([x+(i-1.5)*.2 for x in range(3)], v, .18, color=col, label=lab)
    a.axhline(0, color="#333", lw=.8); a.set_xticks(range(3), ["1%", "2%", "3%"]); a.set_title(s.capitalize()); a.set_xlabel("Noise")
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Change in Chamfer distance (%)\nlower is better"); fig.legend(*ax[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig("results/bare_flow.png", dpi=160)
