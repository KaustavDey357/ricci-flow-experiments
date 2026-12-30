"""CIFAR-10 for Part B: shared 90/10 split of the training file; the official file stays closed until Gate C."""
import os, pickle
from pathlib import Path
import numpy as np, torch
ROOT = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/cifar-10-batches-py"))


def split():
    """Returns (train, val), each (uint8 images n x 3 x 32 x 32, labels)."""
    ds = [pickle.load(open(ROOT / f"data_batch_{i}", "rb"), encoding="latin1") for i in range(1, 6)]
    X = np.concatenate([d["data"] for d in ds]).reshape(-1, 3, 32, 32); y = np.concatenate([np.array(d["labels"]) for d in ds])
    p = np.random.default_rng(0).permutation(len(X)); v, t = p[:len(X) // 10], p[len(X) // 10:]
    return tuple((torch.tensor(X[i]), torch.tensor(y[i])) for i in (t, v))


def probe(val, draw, per_class=100):
    """Class-balanced validation images for the flow measurement; draws 0 and 1 do not overlap."""
    X, y = val; rng = np.random.default_rng(0)
    ix = np.sort(np.concatenate([rng.permutation(np.where(y.numpy() == c)[0])[draw * per_class:(draw + 1) * per_class] for c in range(10)]))
    return X[ix].float() / 255, y[ix]
