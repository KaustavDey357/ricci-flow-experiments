"""PreAct ResNet-18 for 32x32 images that also returns the features after every residual block."""
import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.bn1, self.conv1 = nn.BatchNorm2d(a), nn.Conv2d(a, b, 3, stride, 1, bias=False)
        self.bn2, self.conv2 = nn.BatchNorm2d(b), nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.short = nn.Conv2d(a, b, 1, stride, bias=False) if stride != 1 or a != b else None

    def forward(self, x):
        h = F.relu(self.bn1(x))
        s = self.short(h) if self.short is not None else x
        return self.conv2(F.relu(self.bn2(self.conv1(h)))) + s


class PreActResNet18(nn.Module):
    def __init__(self, classes=10, width=64):
        super().__init__()
        w = [width, width, 2 * width, 4 * width, 8 * width]
        self.conv = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.blocks = nn.ModuleList()
        for i in range(4):
            self.blocks += [Block(w[i], w[i + 1], 1 if i == 0 else 2), Block(w[i + 1], w[i + 1], 1)]
        self.bn, self.fc = nn.BatchNorm2d(w[4]), nn.Linear(w[4], classes)

    def forward(self, x, feats=False):
        out = [x]
        h = self.conv(x); out.append(h)
        for b in self.blocks:
            h = b(h); out.append(h)
        h = F.relu(self.bn(h)).mean((2, 3)); out.append(h)
        logits = self.fc(h)
        return (logits, out) if feats else logits


def flat(h, grid=None):
    """Feature map -> one vector per image; grid: average-pool the map to grid x grid first."""
    if h.dim() == 4 and grid and h.shape[-1] > grid:
        h = F.adaptive_avg_pool2d(h, grid)
    return h.flatten(1)
