"""Which set of smoothing covariates keeps plain smoothing near zero at every strength while still seeing planted flow?"""
import os, pickle, torch
import flow_metrics as fm, gram_flow as gf
torch.set_num_threads(2); torch.manual_seed(0)
d = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/cifar-10-batches-py/data_batch_1"), "rb"), encoding="latin1")
x = torch.tensor(d["data"][:1000] / 255.0, dtype=torch.float32); k = 50
from preact_resnet import PreActResNet18
net = PreActResNet18().train()
with torch.no_grad():
    f = [torch.cat(p) for p in zip(*[[t.flatten(1) for t in net(b, feats=True)[1]] for b in x.view(-1, 3, 32, 32).split(250)])]
S = {"e.3": [.3], "e.05+.3": [.05, .3], "e.05+.2+.5": [.05, .2, .5]}
for nm, h in (("pixels", x), ("random net block 5", f[6]), ("random net block 8", f[9])):
    A = fm.knn_graph(h, k); K = fm.edge_curvature(A); Kn = K / K[A > 0].abs().mean(); i, j = torch.where(torch.triu(A) > 0)
    ll = lambda G: 0.5 * torch.log(gf.dist2(G)[i, j] + 1e-24)
    mv = lambda W, e: h + e * ((W @ h - W.sum(1, keepdim=True) * h) / A.sum(1, keepdim=True))
    Ga = gf.gram(h); la = ll(Ga); one = torch.ones_like(la); kk = K[i, j].double()
    cs = {"flow .05": mv(Kn, .05), "flow .2": mv(Kn, .2), "rev .05": mv(-Kn, .05), **{f"smooth {e}": fm.smooth(h, A, e) for e in (.05, .1, .2, .4, .6)}, "noise": fm.matched_noise(h, A, .8, k, 9),
          "smooth.2+flow.05": mv(Kn, .05) + fm.smooth(h, A, .2) - h}
    print(nm, "corr(curvature, log length)", round(fm.pearson(kk, la), 2))
    for c, b in cs.items():
        dl = ll(gf.gram(b)) - la; r = []
        for es in S.values():
            M = torch.stack([one, la, la ** 2] + [ll(gf.smoothed(Ga, A, e)) - la for e in es], 1)
            res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
            rk, rd = res(kk), res(dl); r.append(fm.pearson(rk, rd)); u = float((rk * rd).sum() / rk.norm() / (dl - dl.mean()).norm())
            if len(es) == 2: uniq = u
        print(f"   {c:18s}", "  ".join(f"{n} {v:+.2f}" for n, v in zip(S, r)), f"| unique {uniq:+.2f}")
