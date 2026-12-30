import sys; from pathlib import Path
S = Path(__file__).resolve().parent; sys.path.insert(0, str(S))
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, guard
h, e = pd.read_csv(S / "power_check.csv"), pd.read_csv(S / "power_check_edge.csv")
kinds = ["curvature flow", "anti flow", "shuffled curvature", "plain smoothing"]
f, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a, d, c, t in ((ax[0], h, "excess", "Paper's coefficient (hop distances)"), (ax[1], e, "edge_excess", "Link-length coefficient (proposed)")):
    for i, k in enumerate(kinds):
        for arch, col, o in (("resnet", "#2a78d6", -.1), ("vit", "#eb6834", .1)):
            v = d[(d.kind == k) & (d.arch == arch)][c]
            a.scatter([i + o] * len(v), v, s=28, color=col, label=arch if i == 0 else None)
    a.axhline(0, color="gray", lw=.8); a.set_xticks(range(4), [k.replace(" ", "\n") for k in kinds]); a.set_title(t)
ax[0].set_ylabel("coefficient minus matched noise\n(a flow should be negative)"); ax[0].legend()
guard.fig(2, "power_check", f, "Known artificial changes applied to untrained features. The paper's coefficient does not turn negative for a real curvature-driven step; the link-length version does, and flips sign for the reverse. Plain smoothing also gives a negative value, so a negative result shows smoothing, not Ricci flow specifically.", S)
