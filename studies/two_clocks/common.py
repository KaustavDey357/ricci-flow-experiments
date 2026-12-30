"""Shared pieces for the depth-vs-training-time study (Idea 5): data, networks with per-layer features, similarity."""
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = "plane car bird cat deer dog frog horse ship truck".split()


def load_cifar(root, files):
    ds = [pickle.load(open(Path(root) / "cifar-10-batches-py" / f, "rb"), encoding="bytes") for f in files]
    X = np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32)
    return X, np.concatenate([d[b"labels"] for d in ds]).astype(int)


def load_train(root):
    return load_cifar(root, [f"data_batch_{i}" for i in range(1, 6)])


def split_indices(y, n_val=5000, per_class=100):
    """Train / validation split of the training file, plus a balanced probe set taken from validation."""
    perm = np.random.default_rng(0).permutation(len(y))
    val, train = perm[:n_val], perm[n_val:]
    probe = np.concatenate([val[y[val] == c][:per_class] for c in range(10)])
    return train, val, probe


class Block(nn.Module):
    def __init__(self, a, b, stride, skip):
        super().__init__()
        self.c1 = nn.Conv2d(a, b, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(b)
        self.c2 = nn.Conv2d(b, b, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(b)
        self.skip, self.stride, self.pad = skip, stride, b - a

    def forward(self, x):
        h = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        if self.skip:   # parameter-free shortcut (subsample + zero channels), as in the CIFAR ResNets
            h = h + F.pad(x[:, :, ::self.stride, ::self.stride], (0, 0, 0, 0, 0, self.pad))
        return F.relu(h)


class ConvNet(nn.Module):
    """ResNet-20 for CIFAR; skip=False removes every shortcut and changes nothing else."""
    def __init__(self, skip=True, width=16, n=3, classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        blocks, a = [], width
        for s in range(3):
            for i in range(n):
                b = width * 2 ** s
                blocks.append(Block(a, b, 2 if s and i == 0 else 1, skip)); a = b
        self.blocks = nn.ModuleList(blocks); self.head = nn.Linear(a, classes)

    def layers(self, x):
        """One vector per image after the stem and every block (average over positions)."""
        x = self.stem(x); out = [x.mean((2, 3))]
        for b in self.blocks:
            x = b(x); out.append(x.mean((2, 3)))
        return out

    def forward(self, x):
        return self.head(self.layers(x)[-1])


class VisionTransformer(nn.Module):
    """The project's ViT, classified from (and measured on) the mean patch token."""
    def __init__(self, dim=128, depth=8):
        super().__init__()
        from transformer_networks import ViT
        self.v = ViT(32, 4, 3, dim, depth, 4, 2, 10, pool="mean", feature_pool="mean")

    def layers(self, x):
        x = self.v._embed(x); out = [x[:, 1:].mean(1)]
        for b in self.v.blocks:
            x = b(x); out.append(x[:, 1:].mean(1))
        out.append(self.v.norm(x)[:, 1:].mean(1))
        return out

    def forward(self, x):
        return self.v.head(self.layers(x)[-1])


def make_net(arch):
    return {"resnet": lambda: ConvNet(True), "plain": lambda: ConvNet(False), "vit": VisionTransformer}[arch]()


def centred_gram(h):
    """Bias-corrected centred Gram matrix (zero diagonal), so CKA does not inflate with feature dimension."""
    h = h.double(); K = h @ h.T; K.fill_diagonal_(0); n = len(K)
    s = K.sum(1) / (n - 2)
    K = K - s[:, None] - s[None, :] + K.sum() / ((n - 1) * (n - 2))
    return K.fill_diagonal_(0)


def cka(a, b):
    A, B = centred_gram(a), centred_gram(b)
    return float((A * B).sum() / torch.sqrt((A * A).sum() * (B * B).sum()))
