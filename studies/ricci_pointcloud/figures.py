import sys; sys.path.insert(0, "ml_pipeline")
import numpy as np, pandas as pd, torch, guard, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tasks import *
m = pd.read_csv("data/manifest.csv", dtype={"shape_id": str}); s = pd.read_csv("data/subset.csv", dtype={"shape_id": str}); D = np.load("data/subset.npz")
guard.profile(m, target="category"); guard.eda_figures(m, target="category")
cats = list(s.category.unique()); B = "#2563eb"
def show(ax, p, c=B): ax.scatter(p[:, 0], p[:, 2], p[:, 1], s=1.2, c=c, lw=0); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1)); [f(-.75, .75) for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim)]; ax.view_init(20, 45)
f, ax = plt.subplots(3, 5, figsize=(13, 8), subplot_kw=dict(projection="3d"))
for j, c in enumerate(cats):
    for i, k in enumerate(np.where((s[s.split == "train"].category == c).values)[0][:3]): show(ax[i, j], D["train"][k])
    ax[0, j].set_title(c)
guard.fig(1, "samples", f, "Three training shapes per category, 2,048 points each. Shapes look intact, with thin parts such as chair legs and lamp poles that smoothing can easily damage.")
f, ax = plt.subplots(figsize=(7, 4))
for c in cats: ax.hist(m[m.category == c].n_unique, bins=60, histtype="step", label=c, density=True)
ax.axvline(2048, color="#333", ls="--"); ax.set_xlabel("points per raw shape"); ax.set_ylabel("density"); ax.legend(frameon=False)
guard.fig(2, "points_per_shape", f, "Points per raw shape. Shapes left of the dashed line (under 2,048 points) are dropped; almost all of them are lamps, so results cover the more detailed lamps only.")
g = torch.Generator().manual_seed(0); f, ax = plt.subplots(5, 5, figsize=(13, 13), subplot_kw=dict(projection="3d"))
for j, c in enumerate(cats):
    x = torch.from_numpy(D["train"][np.where((s[s.split == "train"].category == c).values)[0][3:4]])
    for i, p in enumerate((x, make_noisy(x, g, .01), make_noisy(x, g, .03), make_partial(x, g, .25), make_partial(x, g, .5))): show(ax[i, j], p[0].numpy())
    ax[0, j].set_title(c)
for i, t in enumerate(("clean", "1% noise", "3% noise", "25% hidden", "50% hidden")): ax[i, 0].text2D(-.1, .5, t, transform=ax[i, 0].transAxes, rotation=90, va="center")
guard.fig(4, "task_inputs", f, "What the networks receive. Top row is the target; below are the noisy inputs and the partial inputs built from the same shape.")
t = s.groupby(["category", "split"]).size().unstack()[["train", "val", "test"]]; f, ax = plt.subplots(figsize=(7, 3.5)); t.plot.bar(ax=ax, rot=0, color=[B, "#c9a227", "#8a8f98"]); ax.set_xlabel(""); ax.set_ylabel("shapes"); ax.legend(frameon=False)
guard.fig(4, "subset_sizes", f, "Shapes kept per category and split after removing repeats and near-copies across splits. Training is balanced, so no category dominates.")
print(t)
