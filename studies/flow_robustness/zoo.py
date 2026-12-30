"""Download and load the public models. Weights are read with weights_only=True, so no code in a file can run."""
import os, sys, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from zoo_list import ZOO
from zoo_arch.wide_resnet import WideResNet
from zoo_arch.dm_wide_resnet import DMWideResNet

DIR = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/flow_robustness_models"))


class EasyDict(dict):
    """Harmless stand-in for the settings dictionary stored in one file."""


def read(p):
    """weights_only, plus numpy's plain number types, which some files use for stored accuracies."""
    import numpy as np
    ok = [np.core.multiarray.scalar, np.dtype, *{type(np.dtype(t)) for t in ("f4", "f8", "i8", "i4", "b1")}]
    with torch.serialization.safe_globals(ok + [(np.core.multiarray.scalar, "numpy.core.multiarray.scalar"), (EasyDict, "easydict.EasyDict")]):
        return torch.load(p, map_location="cpu", weights_only=True)


def fetch(name):
    import gdown
    DIR.mkdir(exist_ok=True); p = DIR / f"{name}.pt"
    if not p.exists():
        tmp = DIR / f"{name}.part"
        gdown.download(id=ZOO[name][0], output=str(tmp), quiet=True)
        tmp.rename(p)
    return p


class Zoo(nn.Module):
    """Wraps a model so that stages() yields the functions input -> conv -> block 1 -> ... -> pooled output."""
    def __init__(self, name):
        super().__init__()
        _, depth, code, _, self.pre = ZOO[name]
        if code == "dm":
            self.net = DMWideResNet(10, depth, 10, nn.SiLU)
            self.conv, self.blocks = self.net.init_conv, [b for g in self.net.layer for b in g.block]
            self.bn, self.act, self.fc = self.net.batchnorm, self.net.relu, self.net.logits
        else:
            self.net = WideResNet(depth, 10, 10)
            self.conv = self.net.conv1
            self.blocks = [b for g in (self.net.block1, self.net.block2, self.net.block3) for b in g.layer]
            self.bn, self.act, self.fc = self.net.bn1, self.net.relu, self.net.fc
        sd = read(fetch(name))
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        for pre in ("module.", "model."):
            sd = {k[len(pre):] if k.startswith(pre) else k: v for k, v in sd.items()}
        r = self.net.load_state_dict(sd, strict=False)
        self.mismatch = dict(missing=r.missing_keys, unexpected=[k for k in r.unexpected_keys if not k.startswith("sub_block1")])
        m, s = {"dm": (None, None), "cifar": ((.4914, .4822, .4465), (.2471, .2435, .2616)), "pm1": ((.5,) * 3, (.5,) * 3), "none": ((0.,) * 3, (1.,) * 3)}[self.pre]
        if m is None:
            m, s = (.4914, .4822, .4465), (.2471, .2435, .2616)
        self.register_buffer("m", torch.tensor(m).view(1, 3, 1, 1)); self.register_buffer("s", torch.tensor(s).view(1, 3, 1, 1))
        self.eval()

    def stages(self):
        yield lambda x: self.conv((x - self.m) / self.s)
        yield from self.blocks
        yield lambda h: F.avg_pool2d(self.act(self.bn(h)), 8).flatten(1)

    def forward(self, x):
        for f in self.stages():
            x = f(x)
        return self.fc(x)


if __name__ == "__main__":
    for n in ZOO:
        for attempt in range(3):
            try:
                t = time.time(); p = fetch(n); print(n, f"{p.stat().st_size / 1e6:.0f} MB {time.time() - t:.0f} s", flush=True); break
            except Exception as e:
                print("FAILED", n, attempt, type(e).__name__, str(e)[:200], flush=True); time.sleep(20)
    print("downloads finished", flush=True)
