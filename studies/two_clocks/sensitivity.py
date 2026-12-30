"""Checks made after seeing the main results (labelled post hoc):
A. convolutional nets measured with batch statistics of the probe images, because running averages are unreliable early in training;
B. 'beyond smoothing' with two smoothing strengths (0.05 and 0.3), on real training steps and on changes planted into TRAINED features."""
import json, os, sys, numpy as np, pandas as pd, torch, common as C
from pathlib import Path
from flow_test import *; from measure import gram_rows; from analyse import match, R, H
torch.set_num_threads(2); torch.set_grad_enabled(False)
X, y = C.load_train(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")); _, _, p = C.split_indices(y); yp = torch.tensor(y[p])
st = json.loads((H / "ml_pipeline/pixel_stats.json").read_text()); x = (torch.tensor(X[p]).float() / 255 - torch.tensor(st["mean"]).view(1, 3, 1, 1)) / torch.tensor(st["std"]).view(1, 3, 1, 1)


def coef2(a, b, A):
    i, j = torch.where(torch.triu(A) > 0); a, b = a.double(), b.double(); D = A.double(); ll = lambda h: torch.log((h[i] - h[j]).norm(dim=1) + 1e-12)
    la = ll(a); sm = [ll(a + e * (D @ a / D.sum(1, keepdim=True) - a)) - la for e in (.05, .3)]
    M = torch.stack([torch.ones_like(la), la, la ** 2, *sm, (yp[i] == yp[j]).double()], 1); res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
    return pearson(res(curvature(A, "approx_orc")[i, j].double()), res(ll(b) - la))


def test2(a, b, k=50):
    A, B = knn_graph(a, k), knn_graph(b, k); sh = kept(A, B)
    return coef2(a, b, A) - np.mean([coef2(a, matched_noise_points(a, A, sh, k, s), A) for s in range(3)])


def bn_features(c, s):
    f = R / c / f"seed{s}/features_batchstats.npz"
    if not f.exists():
        ck = torch.load(R / c / f"seed{s}/ckpt.pt"); net = C.make_net(json.loads((R / c / f"seed{s}/done.json").read_text())["args"]["arch"]); net.train(); out = []
        for t in sorted(ck): net.load_state_dict(ck[t]); out.append([q.numpy() for q in net.layers(x)])
        np.savez(f, steps=sorted(ck), **{f"l{l}": np.stack([o[l] for o in out]) for l in range(len(out[0]))})
    z = np.load(f); return z["steps"], [z[f"l{l}"] for l in range(len(z.files) - 1)]


part = sys.argv[1]
if part == "map":
    for c in ("resnet", "plain", "resnet_lrlow", "resnet_lrhigh"):
        D = [bn_features(c, s) for s in range(3)]
        for nm, yy in (("cka", None), ("cka_within", yp)):
            lay = [gram_rows([l[-1:] for l in F], yy) for _, F in D]; tim = [gram_rows([F[-1]], yy) for _, F in D]
            for a in range(3):
                for b in range(3):
                    if a != b and "lr" in c: continue
                    S = (lay[a] @ tim[b].T).numpy(); i, r, inn = match(S, None)
                    print(c, nm, "same" if a == b else "cross", a, b, "rho", round(r, 2), "interior", round(inn, 2), [int(D[b][0][j]) for j in i], "geomean", round(float(np.exp(np.log(D[b][0][i]).mean()))), "best", np.round(S[:-1].max(1), 2).tolist(), flush=True)
if part == "flow":
    rows = []
    for c in ("resnet", "plain"):
        for s in range(3):
            t, F = bn_features(c, s)
            for q in range(49):
                a, b = torch.tensor(F[-1][q]), torch.tensor(F[-1][q + 1]); e = edge_test(a, b, 50, draws=1); rows.append(dict(cfg=c, seed=s, step=int(t[q]), kept=e["kept"], edge=e["edge_excess"], rev=e["edge_excess_rev"]))
    d = pd.DataFrame(rows); d.to_csv(H / "results/sens_batchstats_flow.csv", index=False); d["late"] = d.step >= 1000
    print(d.groupby(["cfg", "seed"])[["kept", "edge", "rev"]].mean().round(3)); print(d.groupby(["cfg", "late"])[["kept", "edge", "rev"]].mean().round(3))
if part == "beyond":
    rows, pl = [], []
    for c in ("resnet", "plain", "vit"):
        for s in range(3):
            z = np.load(R / c / f"seed{s}/features.npz"); h = torch.tensor(z[f"l{int(z['n_layers']) - 1}"])
            for q in range(49): rows.append(dict(cfg=c, seed=s, step=int(z["steps"][q]), b2=test2(h[q], h[q + 1])))
            for t in (25, 37, 49):   # steps about 320, 1,300 and the end: learned features
                a = h[t]; A = knn_graph(a, 50); K = curvature(A, "approx_orc"); Kn = K / K.abs().max(); dg = A.sum(1, keepdim=True); mv = lambda W, e: a + e * (W @ a - W.sum(1, keepdim=True) * a) / dg
                for n, b in {"flow .3": mv(Kn, .3), "reverse .3": mv(-Kn, .3), "smooth .1": mv(A, .1), "smooth .3": mv(A, .3), "smooth .6": mv(A, .6), "smooth .2 + flow .2": mv(A, .2) + mv(Kn, .2) - a}.items(): pl.append(dict(cfg=c, seed=s, at=t, plant=n, b2=test2(a, b)))
    d, g = pd.DataFrame(rows), pd.DataFrame(pl); d.to_csv(H / "results/sens_beyond2.csv", index=False); g.to_csv(H / "results/sens_planted_trained.csv", index=False)
    print(d.groupby(["cfg", "seed"])["b2"].mean().unstack().round(3)); d["late"] = d.step >= 1000; print(d.groupby(["cfg", "late"])["b2"].mean().unstack().round(3)); print(g.groupby(["plant", "at", "cfg"])["b2"].mean().unstack("cfg").round(2)); print(g.groupby("plant")["b2"].agg(["min", "max"]).round(2))
