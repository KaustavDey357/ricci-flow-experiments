"""Steps 1-2: inspect the raw images and the five-task splits (read-only, nothing is trained).
Run in WSL:  .venv/bin/python 01_inspect.py <repo data dir>"""
import gzip, hashlib, pickle, struct, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import guard
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, STATE = Path(sys.argv[1]), Path(__file__).parent
NAMES = {"mnist": [str(i) for i in range(10)], "fmnist": "Tshirt Trouser Pullover Dress Coat Sandal Shirt Sneaker Bag Boot".split(),
         "cifar10": "plane car bird cat deer dog frog horse ship truck".split()}

def idx(p):
    b = p.read_bytes(); nd = b[3]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(struct.unpack(">" + "I" * nd, b[4:4 + 4 * nd]))

def load(name):
    if name != "cifar10":
        r = DATA / {"mnist": "MNIST/raw", "fmnist": "FashionMNIST/raw"}[name]
        return {s: (idx(r / f"{f}-images-idx3-ubyte"), idx(r / f"{f}-labels-idx1-ubyte").astype(int)) for s, f in (("train", "train"), ("heldout", "t10k"))}
    def b(fs):
        ds = [pickle.load(open(DATA / "cifar-10-batches-py" / f, "rb"), encoding="bytes") for f in fs]
        return np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.concatenate([d[b"labels"] for d in ds]).astype(int)
    return {"train": b([f"data_batch_{i}" for i in range(1, 6)]), "heldout": b(["test_batch"])}

D, rows = {n: load(n) for n in NAMES}, []
for n, splits in D.items():
    seen = {}
    for s, (X, y) in splits.items():
        f = X.reshape(len(X), -1)
        h = [hashlib.md5(v.tobytes()).hexdigest() for v in f]
        seen[s] = set(h)
        rows.append(pd.DataFrame({"dataset": n, "split": s, "task": y // 2 + 1, "class_in_task": y % 2, "image_class": [f"{n}_{c}" for c in y],
                                  "pixel_mean": f.mean(1), "pixel_std": f.std(1), "frac_zero": (f == 0).mean(1), "hash": h}))
        print(n, s, X.shape, X.dtype, X.min(), X.max(), "per class", np.bincount(y).tolist(), "exact dup images", len(h) - len(set(h)))
    print(n, "images shared by train and held-out:", len(seen["train"] & seen["heldout"]))
df = pd.concat(rows, ignore_index=True)
p = guard.profile(df.drop(columns="hash"), target="class_in_task", state_dir=STATE)
print("traits", p["traits"]); print("suspects", p["leakage_suspects"])

fig, ax = plt.subplots(6, 10, figsize=(15, 9.6))
for r, n in enumerate(NAMES):
    X, y = D[n]["train"]
    for c in range(10):
        for k in range(2):
            a = ax[2 * r + k, c]; a.imshow(X[np.where(y == c)[0][k]], cmap="gray"); a.axis("off")
            if k == 0: a.set_title(f"T{c // 2 + 1} {NAMES[n][c]}", fontsize=10)
guard.fig(1, "samples", fig, "Two raw images per class. Each neighbouring pair of classes forms one task, so every task is a two-way choice.", STATE)

fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
for a, n in zip(ax, NAMES):
    df[(df.dataset == n) & (df.split == "train")].groupby(["task", "class_in_task"]).size().unstack().plot.bar(ax=a, rot=0, title=n, color=["#4269d0", "#efb118"]); a.set_ylabel("training images")
guard.fig(2, "target_balance", fig, "Training images per class in each task. Classes are equal in fmnist and cifar10 and close to equal in mnist, so accuracy is a fair metric and 50% is chance.", STATE)

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for a, n in zip(ax, NAMES):
    X, y = D[n]["train"]; f = X.reshape(len(X), -1) / 255.0
    m = np.stack([f[y == c].mean(0) for c in range(10)]); M = np.linalg.norm(m[:, None] - m[None], axis=-1)
    im = a.imshow(M, cmap="Blues"); a.set_xticks(range(10), NAMES[n], rotation=60, fontsize=8); a.set_yticks(range(10), NAMES[n], fontsize=8); a.set_title(f"{n}: distance between class means"); plt.colorbar(im, ax=a)
    print(n, "within-task mean distance", [round(float(M[2 * t, 2 * t + 1]), 2) for t in range(5)])
guard.fig(2, "class_distance", fig, "How far apart the average images of the classes are. Small within-task distances mark harder tasks; classes shared in style across tasks are where a new task can overwrite an old one.", STATE)
