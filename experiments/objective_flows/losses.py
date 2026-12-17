"""The heads and losses of Idea 1. Every loss reads the same 512-d channel-mean features of the two views."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#            weight of cross-entropy, weight of SimCLR, labels, pairs
SETTINGS = {"ce": {}, "simclr": {}, "vicreg": {}, "ae": {}, "reg": {}, "ce_randlab": {}, "simclr_randpair": {},
            "mix25": {"ce": .25}, "mix50": {"ce": .5}, "mix75": {"ce": .75}}


def mlp(*dims):
    out = []
    for a, b in zip(dims[:-2], dims[1:-1]):
        out += [nn.Linear(a, b, bias=False), nn.BatchNorm1d(b), nn.ReLU()]
    return nn.Sequential(*out, nn.Linear(dims[-2], dims[-1]))


class Decoder(nn.Module):
    """512 numbers -> 3x32x32, so the reconstruction loss has to go through the same features as the others."""
    def __init__(self, d=512):
        super().__init__()
        self.fc = nn.Linear(d, 256 * 16)
        up = lambda a, b: [nn.Upsample(scale_factor=2), nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
        self.net = nn.Sequential(nn.BatchNorm2d(256), nn.ReLU(), *up(256, 128), *up(128, 64), *up(64, 64), nn.Conv2d(64, 3, 3, 1, 1))

    def forward(self, h):
        return self.net(self.fc(h).view(-1, 256, 4, 4))


def make_heads(setting, d=512):
    if setting in ("ce", "ce_randlab"): return nn.ModuleDict({"cls": nn.Linear(d, 10)})
    if setting == "reg": return nn.ModuleDict({"reg": nn.Linear(d, 1)})
    if setting == "ae": return nn.ModuleDict({"dec": Decoder(d)})
    if setting == "vicreg": return nn.ModuleDict({"proj": mlp(d, 1024, 1024, 1024)})
    if setting.startswith("simclr"): return nn.ModuleDict({"proj": mlp(d, 512, 128)})
    return nn.ModuleDict({"cls": nn.Linear(d, 10), "proj": mlp(d, 512, 128)})


@torch.autocast("cuda", enabled=False)
def nt_xent(z, t=0.2):
    n = len(z) // 2; z = F.normalize(z.float(), dim=1)
    s = (z @ z.T / t).fill_diagonal_(-1e9)
    return F.cross_entropy(s, torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device))


@torch.autocast("cuda", enabled=False)
def vicreg(z):
    a, b = z.float().chunk(2); n, d = a.shape
    inv = F.mse_loss(a, b); var = cov = 0
    for q in (a - a.mean(0), b - b.mean(0)):
        var = var + F.relu(1 - (q.var(0) + 1e-4).sqrt()).mean() / 2
        c = q.T @ q / (n - 1); cov = cov + (c.pow(2).sum() - c.diagonal().pow(2).sum()) / d
    return 25 * inv + 25 * var + cov


def reg_target(y):
    """Class number 0..9 scaled to mean 0, sd 1 (exact constants for ten equally likely classes)."""
    return (y.float() - 4.5) / math.sqrt(8.25)


def loss_fn(setting, heads, h, x, y):
    """h: features of [view 1; view 2]; x: the views themselves; y: labels of the images (random ones for ce_randlab)."""
    yy = torch.cat([y, y])
    if setting in ("ce", "ce_randlab"): return F.cross_entropy(heads["cls"](h).float(), yy)
    if setting == "reg": return F.mse_loss(heads["reg"](h).float()[:, 0], reg_target(yy))
    if setting == "ae": return F.mse_loss(heads["dec"](h).float(), x)
    if setting == "vicreg": return vicreg(heads["proj"](h))
    if setting.startswith("simclr"): return nt_xent(heads["proj"](h))
    w = SETTINGS[setting]["ce"]     # each part is divided by its chance level, so the weights compare like with like
    return w * F.cross_entropy(heads["cls"](h).float(), yy) / math.log(10) + (1 - w) * nt_xent(heads["proj"](h)) / math.log(len(h) - 1)
