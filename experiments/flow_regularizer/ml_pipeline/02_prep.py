"""Steps 4-8: build the splits, the noisy labels and the 10% subset. Nothing is trained.
Run: python 02_prep.py <repo data dir>"""
import sys
from pathlib import Path
import numpy as np
STATE = Path(__file__).parent
sys.path[:0] = [str(STATE), str(STATE.parent)]
import guard
from data import load_cifar, split, noisy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
X, y = load_cifar("cifar10", sys.argv[1], "train")
tr, va = split(y); sub, _ = split(y, 0.1)
assert len(set(tr) | set(va)) == len(y) and not set(tr) & set(va) and set(sub) <= set(tr)
print("train", len(tr), np.bincount(y[tr]).tolist(), "| validation", len(va), np.bincount(y[va]).tolist(), "| 10% subset", len(sub), np.bincount(y[sub]).tolist())
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a, r in zip(ax, (0.0, 0.2, 0.4)):
    z = noisy(y[tr], r, seed=0, classes=10); m = np.zeros((10, 10)); np.add.at(m, (y[tr], z), 1); m /= m.sum(1, keepdims=True)
    print("noise", r, "wrong labels", round(float((z != y[tr]).mean()), 4))
    im = a.imshow(m, cmap="Blues", vmin=0, vmax=1); a.set_title(f"noise {r:.0%}: {(z != y[tr]).mean():.1%} labels wrong"); a.set_xlabel("label given"); a.set_ylabel("true class")
fig.colorbar(im, ax=ax, label="share of class")
guard.fig(4, "splits_and_noise", fig, f"{len(tr):,} images train and {len(va):,} are held back for tuning. Wrong labels are spread evenly over the other nine classes; validation labels stay correct.", STATE)
