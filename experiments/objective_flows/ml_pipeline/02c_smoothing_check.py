"""Which version of the link-length measure stays near zero for plain smoothing of ANY strength and still sees planted flow?
partial: correlation of what is left of curvature and of length change after the controls.
unique:  the same numerator, but relative to the whole length change (semi-partial), so tiny leftovers stay tiny."""
import os, pickle, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
import numpy as np, pandas as pd, torch
STATE = Path(__file__).resolve().parent
sys.path[:0] = [str(STATE.parent)]
import flow_metrics as fm
from backbone import ResNet18
torch.set_num_threads(2)
D = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/cifar-10-batches-py"))
ds = [pickle.load(open(D / f"data_batch_{i}", "rb"), encoding="bytes") for i in range(1, 6)]
X = np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32); y = np.concatenate([d[b"labels"] for d in ds])
SETS = {"0.3": [.3], "0.05+0.3": [.05, .3], "0.1+0.5": [.1, .5], "0.05+0.3+0.9": [.05, .3, .9]}
rows = []
for k in (25, 50):
    for net in range(3):
        rng = np.random.default_rng(100 + net)
        ix = np.concatenate([rng.choice(np.where(y == c)[0], 100, replace=False) for c in range(10)])
        x = torch.tensor(X[ix] / 255.0, dtype=torch.float32); x = (x - x.mean((0, 2, 3), keepdim=True)) / x.std((0, 2, 3), keepdim=True)
        torch.manual_seed(net); m = ResNet18(64).train()
        F_ = [torch.cat(p) for p in zip(*[m.clouds(b, "gap") for b in x.split(250)])]
        for l in (1, 3, 5, 7, 9):
            h = F_[l]; A = fm.knn_graph(h, k); K = fm.edge_curvature(A); Kn = K / K[A > 0].abs().mean()
            i, j = torch.where(torch.triu(A) > 0); kk = K[i, j].double()
            ll = lambda q: torch.log((q[i].double() - q[j].double()).norm(dim=1) + 1e-12)
            mv = lambda W, e: h + e * (W @ h - W.sum(1, keepdim=True) * h) / A.sum(1, keepdim=True)
            la = ll(h); one = torch.ones_like(la); pre = {e: ll(fm.smooth(h, A, e)) - la for e in (.05, .1, .3, .5, .9)}
            steps = {("flow", e): mv(Kn, e) for e in (.05, .2)} | {("reversed", e): mv(-Kn, e) for e in (.05, .2)}
            steps |= {("smoothing", e): fm.smooth(h, A, e) for e in (.02, .1, .2, .4, .6, .8)}
            steps |= {("smoothing + flow", .2): mv(Kn, .05) + fm.smooth(h, A, .2) - h}
            steps |= {("noise", .8): fm.matched_noise(h, A, .8, k, 9)}
            if l < 9: steps[("untrained step", 0)] = F_[l + 1]
            for (kind, e), b in steps.items():
                dl = ll(b) - la
                for s, es in SETS.items():
                    M = torch.stack([one, la, la ** 2] + [pre[q] for q in es], 1)
                    res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
                    rk, rd = res(kk), res(dl)
                    rows.append(dict(k=k, net=net, layer=l, kind=kind, eps=e, controls=s, partial=fm.pearson(rk, rd),
                                     unique=float((rk * rd).sum() / (rk.norm() * (dl - dl.mean()).norm()))))
    print("k", k, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(STATE / "smoothing_check.csv", index=False)
pd.set_option("display.width", 220)
for v in ("partial", "unique"):
    print("\n", v); t = R.groupby(["kind", "controls"])[v].agg(["mean", "min", "max"]).round(2)
    print(t.apply(lambda r: f"{r['mean']:+.2f} [{r['min']:+.2f},{r['max']:+.2f}]", axis=1).unstack().to_string())
