"""CIFAR-style ResNet-18 (3x3 stem, no max-pool) that returns one feature cloud per layer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b)
        self.c2, self.b2 = nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b)
        self.skip = nn.Sequential() if stride == 1 and a == b else nn.Sequential(
            nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        h = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(h + self.skip(x))


class ResNet18(nn.Module):
    LAYERS = ["input", "stem"] + [f"block{i}" for i in range(1, 9)]

    def __init__(self, width=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        blocks, a = [], width
        for i, b in enumerate([width, 2 * width, 4 * width, 8 * width]):
            blocks += [Block(a, b, 1 if i == 0 else 2), Block(b, b, 1)]
            a = b
        self.blocks = nn.ModuleList(blocks)
        self.dim = a

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        return x.mean((2, 3))

    @torch.no_grad()
    def clouds(self, x, pool):
        """pool='flat': every activation; pool='gap': channel means (input is always flat)."""
        f = (lambda h: h.flatten(1)) if pool == "flat" else (lambda h: h.mean((2, 3)))
        out = [x.flatten(1)]
        x = self.stem(x); out.append(f(x))
        for b in self.blocks:
            x = b(x); out.append(f(x))
        return out
