"""Split MNIST, Split Fashion-MNIST and Split CIFAR-10 (images flattened, CIFAR as HxWxC): 5 two-class tasks (classes 0/1, 2/3, 4/5, 6/7, 8/9)."""
import pickle, struct
from pathlib import Path
import numpy as np

NAMES = {"mnist": [str(i) for i in range(10)],
         "fmnist": "Tshirt Trouser Pullover Dress Coat Sandal Shirt Sneaker Bag Boot".split(),
         "cifar10": "plane car bird cat deer dog frog horse ship truck".split()}


def _idx(p):
    b = Path(p).read_bytes(); nd = b[3]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(struct.unpack(">" + "I" * nd, b[4:4 + 4 * nd]))


def load_raw(name, root):
    """{'train'|'official_test': (uint8 images flattened, labels)}"""
    root = Path(root)
    if name in ("mnist", "fmnist"):
        r = root / {"mnist": "MNIST", "fmnist": "FashionMNIST"}[name] / "raw"
        get = lambda f: (_idx(r / f"{f}-images-idx3-ubyte").reshape(-1, 784), _idx(r / f"{f}-labels-idx1-ubyte").astype(int))
        return {"train": get("train"), "official_test": get("t10k")}
    def batches(fs):
        ds = [pickle.load(open(root / "cifar-10-batches-py" / f, "rb"), encoding="bytes") for f in fs]
        X = np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).reshape(-1, 3072)
        return X, np.concatenate([d[b"labels"] for d in ds]).astype(int)
    return {"train": batches([f"data_batch_{i}" for i in range(1, 6)]), "official_test": batches(["test_batch"])}


def task_split(y, per_class=500):
    """Shared split: validation = first 10% of default_rng(0).permutation(n_train).
    Returns per task: train indices, validation indices, balanced probe indices (subset of validation)."""
    n = len(y)
    perm = np.random.default_rng(0).permutation(n)
    val, train = perm[: n // 10], perm[n // 10:]
    tasks = []
    for t in range(5):
        tr, va = train[y[train] // 2 == t], val[y[val] // 2 == t]
        by = [va[y[va] % 2 == c] for c in (0, 1)]
        m = min(per_class, len(by[0]), len(by[1]))
        tasks.append((tr, va, np.concatenate([b[:m] for b in by])))
    return tasks
