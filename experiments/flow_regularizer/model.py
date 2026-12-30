"""CIFAR ResNet-18 (width 64 = standard) that also returns pooled features after each residual block."""
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, a, b, s):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b)
        self.c2, self.b2 = nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b)
        self.skip = nn.Identity() if s == 1 and a == b else nn.Sequential(nn.Conv2d(a, b, 1, s, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.skip(x))


class ResNet18(nn.Module):
    def __init__(self, classes=10, width=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        dims, strides, a, blocks = [1, 1, 2, 2, 4, 4, 8, 8], [1, 1, 2, 1, 2, 1, 2, 1], width, []
        for m, s in zip(dims, strides):
            blocks.append(Block(a, width * m, s)); a = width * m
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(a, classes)

    def forward(self, x, features=False):
        x, feats = self.stem(x), []
        for b in self.blocks:
            x = b(x)
            if features:
                feats.append(F.adaptive_avg_pool2d(x, 2).flatten(1))
        out = self.head(x.mean((2, 3)))
        return (out, feats) if features else out
