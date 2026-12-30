"""CIFAR arrays, fixed split, symmetric label noise."""
import pickle
from pathlib import Path
import numpy as np


def load_cifar(name, root, part):
    root = Path(root)
    if name == "cifar10":
        files, key = [f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)] if part == "train" else ["cifar-10-batches-py/test_batch"], b"labels"
    else:
        files, key = [f"cifar-100-python/{part}"], b"fine_labels"
    ds = [pickle.load(open(root / f, "rb"), encoding="bytes") for f in files]
    return np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32), np.concatenate([d[key] for d in ds]).astype(np.int64)


def split(y, fraction=1.0):
    """Class-balanced: 10% validation, rest training. fraction keeps that share of the training part."""
    rng, tr, va = np.random.default_rng(0), [], []
    for c in np.unique(y):
        i = rng.permutation(np.where(y == c)[0]); n = len(i) // 10
        va.append(i[:n]); tr.append(i[n:][: round(fraction * (len(i) - n))])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))


def noisy(y, rate, seed, classes):
    """Exactly `rate` of the labels of each class move to a different class, chosen evenly."""
    rng, z = np.random.default_rng(1000 + seed), y.copy()
    for c in range(classes):
        i = rng.permutation(np.where(y == c)[0])[: round(rate * (y == c).sum())]
        z[i] = (c + rng.integers(1, classes, len(i))) % classes
    return z
