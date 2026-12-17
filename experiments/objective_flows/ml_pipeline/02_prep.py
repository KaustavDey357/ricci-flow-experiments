"""Steps 4-8: split and preprocessing checks. No model is fitted; the official test file is not opened."""
import hashlib, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
STATE = Path(__file__).resolve().parent
sys.path[:0] = [str(STATE), str(STATE.parent)]
import guard, data
torch.set_num_threads(2)
X, y = data.load(); s = data.split(y)
H = np.array([hashlib.md5(v.numpy().tobytes()).hexdigest() for v in X])
assert not set(H[s["train"]]) & set(H[s["val"]]) and set(s["probe_val"]) <= set(s["val"]) and set(s["probe_train"]) <= set(s["train"])
cnt = {k: np.bincount(y[v], minlength=10) for k, v in s.items()}
for k, v in cnt.items(): print(k, v.sum(), v.tolist())
t = data.normalise(X[s["train"]]); print("normalised training pixels: mean", t.mean((0, 2, 3)).numpy().round(3), "sd", t.std((0, 2, 3)).numpy().round(3)); del t
fig, ax = plt.subplots(figsize=(8, 3.4)); w = 0.4
ax.bar(np.arange(10) - w / 2, cnt["train"], w, label="training (45,000)"); ax.bar(np.arange(10) + w / 2, cnt["val"], w, label="validation (5,000)")
ax.set_xticks(range(10), "plane car bird cat deer dog frog horse ship truck".split()); ax.set_ylabel("images"); ax.legend()
guard.fig(4, "split_sizes", fig, "Images per class after the shared 90/10 split: every class keeps about 4,500 training and 500 validation images, and no image is in both parts.", STATE)
ix = s["train"][:8]; g = torch.Generator().manual_seed(0); V = [data.augment(X[ix], g) for _ in range(2)]
m, d = (torch.tensor(v).view(1, 3, 1, 1) for v in (data.MEAN, data.STD))
fig, ax = plt.subplots(3, 8, figsize=(12, 4.6))
for c in range(8):
    for r, im in enumerate((X[ix][c] / 255.0, *[(v * d + m)[c].clamp(0, 1) for v in V])):
        ax[r, c].imshow(im.permute(1, 2, 0)); ax[r, c].axis("off")
for r, n in enumerate(("original", "view 1", "view 2")): ax[r, 0].set_title(n, fontsize=9, loc="left")
guard.fig(8, "views", fig, "Original images and the two random views every loss is trained on: crop, flip, colour change and occasional greyscale. All losses get the same kind of views.", STATE)
