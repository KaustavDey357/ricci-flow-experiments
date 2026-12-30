"""Small denoising and completion networks with an optional flow layer (same parameter count in every arm)."""
import torch, torch.nn as nn
from ricci_layer import FlowLayer

def mlp(*d): return nn.Sequential(*[m for a, b in zip(d, d[1:]) for m in (nn.Linear(a, b), nn.LayerNorm(b), nn.GELU())])

def gather(h, idx):
    B, N, k = idx.shape
    return torch.gather(h, 1, idx.reshape(B, N*k, 1).expand(-1, -1, h.shape[-1])).view(B, N, k, -1)

class Denoiser(nn.Module):
    """EdgeConv blocks; the flow layer smooths features after blocks 1 and 2 and the output points."""
    def __init__(self, arm="none", w=64, k=16):
        super().__init__(); self.k = k
        self.e = nn.ModuleList([mlp(2*3, w, w), mlp(2*w, w, w), mlp(2*w, w, w)])
        self.f = nn.ModuleList([FlowLayer(arm, k) for _ in range(3)])
        self.head = nn.Sequential(mlp(3*w, 128), nn.Linear(128, 3))
    def forward(self, x):
        idx = torch.cdist(x, x).topk(self.k+1, largest=False).indices[..., 1:]
        h, feats = x, []
        for i, e in enumerate(self.e):
            nb = gather(h, idx); h = e(torch.cat([nb-h[:, :, None], h[:, :, None].expand_as(nb)], -1)).max(2).values
            if i < 2: h = self.f[i](x, h)
            feats.append(h)
        return self.f[2](x + self.head(torch.cat(feats, -1)))

class Completer(nn.Module):
    """PCN-style: global code, 512 coarse points, folding to 2048; flow on coarse and fine points."""
    def __init__(self, arm="none", k=16, coarse=512, up=4):
        super().__init__(); self.c, self.up = coarse, up
        self.enc1, self.enc2 = mlp(3, 64, 128), mlp(256, 256, 512)
        self.dec = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 3*coarse))
        self.fold = nn.Sequential(mlp(512+3+2, 128, 128), nn.Linear(128, 3))
        self.register_buffer("grid", torch.tensor([[-.03, -.03], [-.03, .03], [.03, -.03], [.03, .03]]))
        self.f = nn.ModuleList([FlowLayer(arm, k) for _ in range(2)])
    def forward(self, x):
        h = self.enc1(x); h = torch.cat([h, h.max(1, keepdim=True).values.expand_as(h)], -1); g = self.enc2(h).max(1).values
        c = self.f[0](self.dec(g).view(-1, self.c, 3)); B = len(x)
        p = c.repeat_interleave(self.up, 1); t = self.grid.repeat(self.c, 1).expand(B, -1, -1)
        return c, self.f[1](p + self.fold(torch.cat([p, t, g[:, None].expand(-1, p.shape[1], -1)], -1)))

def chamfer(a, b):
    d = torch.cdist(a, b); return (d.min(2).values.mean(1) + d.min(1).values.mean(1))/2
