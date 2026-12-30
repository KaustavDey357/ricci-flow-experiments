"""CIFAR-10 split, probe images and GPU augmentations shared by every setting of Idea 1."""
import os, pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

DATA = Path(os.environ.get("RICCI_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data"))) / "cifar-10-batches-py"
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)  # usual CIFAR-10 constants, nothing fitted here


def load(official=False):
    """uint8 images (n,3,32,32) and labels; the official test file is read only when asked for (step 14)."""
    ds = [pickle.load(open(DATA / f, "rb"), encoding="bytes") for f in (["test_batch"] if official else [f"data_batch_{i}" for i in range(1, 6)])]
    return (torch.from_numpy(np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32)),
            torch.from_numpy(np.concatenate([d[b"labels"] for d in ds]).astype(np.int64)))


def split(y):
    """Validation = first 10% of default_rng(0).permutation(50,000). Probes = 200 images per class from each part."""
    y = np.asarray(y); perm = np.random.default_rng(0).permutation(len(y))
    val, train = perm[:len(y) // 10], perm[len(y) // 10:]
    pick = lambda part: np.concatenate([part[y[part] == c][:200] for c in range(10)])
    return {"train": train, "val": val, "probe_train": pick(train), "probe_val": pick(val)}


def normalise(x):
    m, s = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x.float() / 255 - m) / s


def augment(x, g):
    """SimCLR-style view of a uint8 batch: random resized crop, flip, colour jitter, greyscale. Per image, on the GPU."""
    n, dev = len(x), x.device
    u = lambda *s: torch.rand(*s, generator=g, device=dev)
    x = x.float() / 255
    area = 0.2 + 0.8 * u(n); ratio = torch.exp((u(n) * 2 - 1) * np.log(4 / 3))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    cx, cy = (u(n) * 2 - 1) * (1 - w), (u(n) * 2 - 1) * (1 - h)
    flip = torch.where(u(n) < 0.5, -1.0, 1.0); zero = torch.zeros(n, device=dev)
    theta = torch.stack([torch.stack([w * flip, zero, cx], 1), torch.stack([zero, h, cy], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    grey = lambda v: (v * torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
    f = lambda amp: (1 + (u(n, 1, 1, 1) * 2 - 1) * amp)
    j = (x * f(0.4)).clamp(0, 1)                                             # brightness
    m = grey(j).mean((2, 3), keepdim=True); j = ((j - m) * f(0.4) + m).clamp(0, 1)    # contrast
    q = grey(j); j = ((j - q) * f(0.4) + q).clamp(0, 1)                      # saturation
    a = (u(n) * 2 - 1) * 0.1 * 2 * np.pi; c, s = a.cos(), a.sin(); k = (1 - c) / 3; r = s / 3 ** 0.5   # hue: rotation about grey
    R = torch.stack([c + k, k - r, k + r, k + r, c + k, k - r, k - r, k + r, c + k], 1).view(n, 3, 3)
    j = torch.einsum("nij,njhw->nihw", R, j).clamp(0, 1)
    x = torch.where(u(n, 1, 1, 1) < 0.8, j, x)
    x = torch.where(u(n, 1, 1, 1) < 0.2, grey(x).expand_as(x), x)
    m, s = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - m) / s
