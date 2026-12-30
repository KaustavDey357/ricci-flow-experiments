"""No training: correctness of the layer, and whether a bare Ricci step denoises known shapes."""
import os, sys, time, csv
import numpy as np, torch
torch.set_num_threads(2)
from ricci_layer import *
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.dont_write_bytecode = True
from ricci_curvatures import Ricci_Curvature_Calculator
from scipy.sparse import csr_matrix

def unit(v): return v / v.norm(dim=-1, keepdim=True)
def sphere(n): return unit(torch.randn(n, 3))
def torus(n, R=.7, r=.3):
    out = []
    while sum(map(len, out)) < n:
        u, v, w = torch.rand(3, n); u, v = u*2*np.pi, v*2*np.pi
        keep = w < (R + r*torch.cos(v))/(R+r); u, v = u[keep], v[keep]
        out.append(torch.stack([(R+r*torch.cos(v))*torch.cos(u), (R+r*torch.cos(v))*torch.sin(u), r*torch.sin(v)], -1))
    return torch.cat(out)[:n]
def cube(n, a=.577):
    p = (torch.rand(n, 3)*2-1)*a; f = torch.randint(0, 3, (n,)); s = torch.randint(0, 2, (n,))*2.-1
    p[torch.arange(n), f] = s*a; return p
SD = {"sphere": lambda p: (p.norm(dim=-1)-1).abs(),
      "torus": lambda p: (((p[..., :2].norm(dim=-1)-.7)**2 + p[..., 2]**2).sqrt()-.3).abs(),
      "cube": lambda p: (lambda q: ((q.clamp(min=0).norm(dim=-1)) + q.max(-1).values.clamp(max=0)).abs())(p.abs()-.577)}
GEN = {"sphere": sphere, "torus": torus, "cube": cube}
def chamfer(a, b):
    d = torch.cdist(a, b); return (d.min(2).values.mean(1) + d.min(1).values.mean(1))/2

# 1. matches the repo's curvature
torch.manual_seed(0)
x = torus(300)[None]; A = knn_adjacency(x, 16); K = approx_orc(A)
ref = Ricci_Curvature_Calculator(csr_matrix(A[0].numpy())).approx_ollivier_ricci().toarray()
print("max |curvature - repo| =", np.abs(K[0].numpy()-ref).max())
# 2. edges follow the flow: correlation of curvature with length change after a small step
W, K, A = edge_weights(x, 16, "ricci"); y = x + 0.1*flow_displacement(x, W)
i, j = torch.triu(A[0], 1).nonzero(as_tuple=True)
d0, d1 = (x[0, i]-x[0, j]).norm(dim=-1), (y[0, i]-y[0, j]).norm(dim=-1)
print("corr(curvature, relative length change) =", np.corrcoef(K[0, i, j], d1/d0-1)[0, 1])
l = FlowLayer("ricci"); z = x.clone().requires_grad_(); l(z).sum().backward(); print("gradient ok:", l.raw.grad is not None and z.grad.isfinite().all().item())

# 3. bare denoising: step size and step count picked on tuning clouds, scored on fresh clouds
grid_eta, steps = [.25, .5, 1., 2., 4.], 8
def run(noisy, arm, eta):
    p, outs = noisy, [noisy]
    for _ in range(steps):
        if arm == "random":
            W, _, _ = edge_weights(p, 16, "ricci"); s = flow_displacement(p, W).norm(dim=-1, keepdim=True)
            p = p + eta*s*unit(torch.randn_like(p))
        else:
            W, _, _ = edge_weights(p, 16, arm); p = p + eta*flow_displacement(p, W)
        outs.append(p)
    return outs
rows = []
for shape in GEN:
    for sig in (.01, .02, .03):
        sets = {}
        for split, seed in (("tune", 1), ("score", 2)):
            torch.manual_seed(seed)
            c = torch.stack([GEN[shape](1024) for _ in range(6)]); ref_c = torch.stack([GEN[shape](2048) for _ in range(6)])
            sets[split] = (c + sig*torch.randn_like(c), ref_c)
        n, r = sets["score"]; base = chamfer(n, r); bsd = SD[shape](n).mean(1)
        for arm in ARMS[1:]:
            best = min(((chamfer(p, sets["tune"][1]).mean().item(), eta, t) for eta in grid_eta for t, p in enumerate(run(sets["tune"][0], arm, eta))))
            p = run(n, arm, best[1])[best[2]]; cd = chamfer(p, r)
            rows.append(dict(shape=shape, noise=sig, arm=arm, eta=best[1], steps=best[2],
                             cd_noisy=base.mean().item(), cd=cd.mean().item(), cd_change_pct=100*(cd/base-1).mean().item(), cd_change_sd=(100*(cd/base-1)).std().item(),
                             surf_change_pct=100*(SD[shape](p).mean(1)/bsd-1).mean().item()))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
os.makedirs("results", exist_ok=True)
with open("results/bare_flow.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
# 4. layer cost
for dev in ("cpu", "cuda"):
    if dev == "cuda" and not torch.cuda.is_available(): continue
    for N in (1024, 2048):
        b = torch.randn(8, N, 3, device=dev); edge_weights(b, 16, "ricci"); t = time.time()
        for _ in range(5): edge_weights(b, 16, "ricci")
        if dev == "cuda": torch.cuda.synchronize()
        print(dev, N, "batch 8: ms per layer call", round((time.time()-t)/5*1000, 1))
