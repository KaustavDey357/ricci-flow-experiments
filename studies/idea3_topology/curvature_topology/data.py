"""Data for Idea 3. Validation points are never trained on; the official test files are never opened."""
import gzip, os, pickle
from pathlib import Path
import numpy as np
from . import shapes

DATA = Path(os.environ.get("RICCI_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data")))
PAIRS = {"mnist_1v7": ("mnist", 1, 7), "cifar_plane_car": ("cifar", 0, 1)}
NAMES = list(shapes.SHAPES) + list(PAIRS)


def _raw(kind):
    if kind == "mnist":
        d = DATA / "MNIST" / "raw"
        def rd(stem, off):
            p = d / stem
            b = p.read_bytes() if p.exists() else gzip.open(str(p) + ".gz").read()
            return np.frombuffer(b, np.uint8, offset=off)
        return rd("train-images-idx3-ubyte", 16).reshape(-1, 784), rd("train-labels-idx1-ubyte", 8).astype(int)
    b = [pickle.load(open(DATA / "cifar-10-batches-py" / f"data_batch_{i}", "rb"), encoding="bytes") for i in range(1, 6)]
    return np.concatenate([q[b"data"] for q in b]), np.concatenate([q[b"labels"] for q in b])


def load(name, seed, n_train=2000, n_probe=1000):
    """(X_train, y_train, X_val, y_val), floats. Shapes: fresh draws per seed. Images: the 90/10 split shared with
    the continual-learning studies, probe = up to n_probe/2 validation images per class."""
    if name in shapes.SHAPES:
        return (*shapes.make(name, n_train, 10_000 + seed), *shapes.make(name, n_probe, 20_000 + seed))
    kind, a, b = PAIRS[name]
    X, y = _raw(kind)
    perm = np.random.default_rng(0).permutation(len(X)); nv = len(X) // 10
    val, tr = perm[:nv], perm[nv:]
    tr = tr[np.isin(y[tr], (a, b))]
    rng = np.random.default_rng(seed)
    pick = [rng.permutation(val[y[val] == c]) for c in (a, b)]
    m = min(n_probe // 2, *map(len, pick))
    pr = np.concatenate([p[:m] for p in pick])
    f = lambda ix: ((X[ix] / 255.0).astype(np.float32), (y[ix] == b).astype(np.int64))
    return (*f(tr), *f(pr))
