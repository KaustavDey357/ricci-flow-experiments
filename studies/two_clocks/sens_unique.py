"""Post hoc: semi-partial 'unique' measure (definition from objective_flows/flow_metrics.py, plus same-class links) on
real training steps and on changes planted into trained features. Two smoothing strengths removed, scored against the whole length change."""
import numpy as np, pandas as pd, torch, os, common as C
from flow_test import *; from analyse import R, H
torch.set_num_threads(2); _, y = C.load_train(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")); _, _, p = C.split_indices(y); yp = torch.tensor(y[p])
def uniq(a, b, A):
    i, j = torch.where(torch.triu(A) > 0); a, b = a.double(), b.double(); D = A.double(); ll = lambda h: torch.log((h[i] - h[j]).norm(dim=1) + 1e-12)
    la = ll(a); dl = ll(b) - la; sm = [ll(a + e * (D @ a / D.sum(1, keepdim=True) - a)) - la for e in (.05, .3)]
    M = torch.stack([torch.ones_like(la), la, la ** 2, *sm, (yp[i] == yp[j]).double()], 1); res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
    rk = res(curvature(A, "approx_orc")[i, j].double()); return float((rk * res(dl)).sum() / (rk.norm() * (dl - dl.mean()).norm()))
def test(a, b):
    A, B = knn_graph(a, 50), knn_graph(b, 50); sh = kept(A, B)
    return uniq(a, b, A) - np.mean([uniq(a, matched_noise_points(a, A, sh, 50, s), A) for s in range(3)])
rows, pl = [], []
for c in ("resnet", "plain", "vit", "resnet_random", "vit_random"):
    for s in range(3):
        z = np.load(R / c / f"seed{s}/features.npz"); h = torch.tensor(z[f"l{int(z['n_layers']) - 1}"])
        for q in range(49): rows.append(dict(cfg=c, seed=s, step=int(z["steps"][q]), u=test(h[q], h[q + 1]), u_rev=test(h[q + 1], h[q])))
        if "random" in c: continue
        for t in (25, 37, 49):
            a = h[t]; A = knn_graph(a, 50); K = curvature(A, "approx_orc"); Kn = K / K.abs().max(); dg = A.sum(1, keepdim=True); mv = lambda W, e: a + e * (W @ a - W.sum(1, keepdim=True) * a) / dg
            for n, b in {"flow": mv(Kn, .3), "reverse": mv(-Kn, .3), "smooth .1": mv(A, .1), "smooth .3": mv(A, .3), "smooth .6": mv(A, .6), "smooth .2 + flow .2": mv(A, .2) + mv(Kn, .2) - a}.items(): pl.append(dict(cfg=c, seed=s, at=t, plant=n, u=test(a, b)))
d, g = pd.DataFrame(rows), pd.DataFrame(pl); d.to_csv(H / "results/sens_unique.csv", index=False); g.to_csv(H / "results/sens_unique_planted.csv", index=False)
print(d.groupby(["cfg", "seed"])[["u", "u_rev"]].mean().unstack().round(3)); d["late"] = d.step >= 1000; print(d.groupby(["cfg", "late"])[["u", "u_rev"]].mean().unstack().round(3)); print(g.groupby(["plant", "at", "cfg"])["u"].mean().unstack("cfg").round(2)); print(g.groupby("plant")["u"].agg(["min", "max"]).round(2))
