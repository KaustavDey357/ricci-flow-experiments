"""Corruptions. Shapes are centred with radius 1, 2,048 points. Nothing here is fitted to data."""
import torch

def pick(x, n, g):
    idx = torch.rand(x.shape[:2], device=x.device, generator=g).argsort(1)[:, :n]
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, 3))

def make_noisy(x, g, sigma=None):
    """1,024 random points plus Gaussian noise; sigma drawn per shape from 1-3% of the radius unless given."""
    p = pick(x, 1024, g)
    s = torch.rand(len(x), 1, 1, device=x.device, generator=g)*.02+.01 if sigma is None else sigma
    return p + s*torch.randn(p.shape, device=x.device, generator=g)

def make_partial(x, g, frac=None):
    """Hide the fraction (25-50%) of points nearest a random viewpoint, then resample 1,024 of the rest."""
    B, N, _ = x.shape
    v = torch.randn(B, 1, 3, device=x.device, generator=g); v = v/v.norm(dim=-1, keepdim=True)
    f = torch.rand(B, device=x.device, generator=g)*.25+.25 if frac is None else torch.full((B,), frac, device=x.device)
    rank = (x-v).norm(dim=-1).argsort(1).argsort(1)              # 0 = nearest to the viewpoint
    r = torch.rand(B, N, device=x.device, generator=g) + (rank < (f*N).long()[:, None])*10.
    return torch.gather(x, 1, r.argsort(1)[:, :1024, None].expand(-1, -1, 3))   # at least 1,024 points always remain
