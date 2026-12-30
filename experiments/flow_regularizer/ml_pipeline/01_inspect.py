"""Steps 1-2: look at the raw CIFAR-10 images, read-only. Nothing is trained.
Run: python 01_inspect.py <repo data dir>"""
import hashlib, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
STATE = Path(__file__).parent
sys.path.insert(0, str(STATE))
import guard
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(sys.argv[1]) / "cifar-10-batches-py"
NAMES = "plane car bird cat deer dog frog horse ship truck".split()

def load(files):
    ds = [pickle.load(open(ROOT / f, "rb"), encoding="bytes") for f in files]
    return np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.concatenate([d[b"labels"] for d in ds])

D = {"train": load([f"data_batch_{i}" for i in range(1, 6)]), "official_test": load(["test_batch"])}
rows, seen = [], {}
for s, (X, y) in D.items():
    f = X.reshape(len(X), -1); h = [hashlib.md5(v.tobytes()).hexdigest() for v in f]; seen[s] = set(h)
    print(s, X.shape, X.dtype, X.min(), X.max(), "per class", np.bincount(y).tolist(), "exact repeats", len(h) - len(seen[s]))
    rows.append(pd.DataFrame({"split": s, "label": [NAMES[c] for c in y], "pixel_mean": f.mean(1), "pixel_std": f.std(1)}))
print("images in both files:", len(seen["train"] & seen["official_test"]))
df = pd.concat(rows, ignore_index=True)
p = guard.profile(df, target="label", state_dir=STATE); print(p["traits"], p["leakage_suspects"])

X, y = D["train"]
fig, ax = plt.subplots(2, 10, figsize=(13, 2.9))
for c in range(10):
    for r in range(2):
        ax[r, c].imshow(X[np.where(y == c)[0][r]]); ax[r, c].axis("off")
    ax[0, c].set_title(NAMES[c], fontsize=10)
guard.fig(1, "samples", fig, "Two raw images from each of the ten classes. Images are tiny (32x32), so some are hard even for people.", STATE)
fig, ax = plt.subplots(figsize=(8, 3)); n = np.bincount(y); ax.bar(NAMES, n, color="#4269d0"); ax.set_ylabel("training images")
guard.fig(2, "target_balance", fig, f"Every class has between {n.min():,} and {n.max():,} training images, so plain accuracy is fair and guessing scores 10%.", STATE)
fig, ax = plt.subplots(figsize=(8, 3)); z = df[df.split == "train"]
ax.boxplot([z[z.label == c].pixel_mean for c in NAMES], tick_labels=NAMES, showfliers=False); ax.set_ylabel("mean brightness")
guard.fig(2, "brightness", fig, "Average brightness per class. Planes and ships are brighter, but the ranges overlap heavily, so brightness alone cannot solve the task.", STATE)
