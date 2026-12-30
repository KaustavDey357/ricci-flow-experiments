"""Can each measure see a curvature-driven step that we plant ourselves? Untrained networks only, nothing is fitted."""
import os, pickle, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
STATE = Path(__file__).resolve().parent
sys.path[:0] = [str(STATE), str(STATE.parent)]
import guard, flow_metrics as fm
from backbone import ResNet18
torch.set_num_threads(2)
D = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/cifar-10-batches-py"))
ds = [pickle.load(open(D / f"data_batch_{i}", "rb"), encoding="bytes") for i in range(1, 6)]
X = np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32); y = np.concatenate([d[b"labels"] for d in ds])


def planted(h, kind, eps, k, seed):
    A = fm.knn_graph(h, k); K = fm.edge_curvature(A)
    if kind == "noise":
        return h + 0.3 * eps * fm.shaped_noise(h, 999 + seed)
    if kind == "smoothing":
        return fm.smooth(h, A, eps)
    W = K / K.abs().max()
    if kind == "reversed":
        W = -W
    if kind == "shuffled curvature":
        i, j = torch.where(torch.triu(A) > 0)
        v = W[i, j][torch.randperm(len(i), generator=torch.Generator().manual_seed(seed))]
        W = torch.zeros_like(W); W[i, j] = v; W[j, i] = v
    return h + eps * (W @ h - W.sum(1, keepdim=True) * h) / A.sum(1, keepdim=True)


k, rows = 25, []
for net in range(3):
    rng = np.random.default_rng(100 + net)
    ix = np.concatenate([rng.choice(np.where(y == c)[0], 100, replace=False) for c in range(10)])
    x = torch.tensor(X[ix] / 255.0, dtype=torch.float32); x = (x - x.mean((0, 2, 3), keepdim=True)) / x.std((0, 2, 3), keepdim=True)
    torch.manual_seed(net); m = ResNet18(64).train()
    F_ = [torch.cat(p) for p in zip(*[m.clouds(b, "gap") for b in x.split(250)])]
    for l in range(1, 9):
        rows.append(dict(net=net, layer=l, kind="untrained network step", eps=0, **fm.step_test(F_[l], F_[l + 1], k)))
    for l in (1, 5, 9):
        for kind in ("curvature flow", "reversed", "shuffled curvature", "smoothing", "noise"):
            for eps in (0.2, 1.0):
                rows.append(dict(net=net, layer=l, kind=kind, eps=eps, **fm.step_test(F_[l], planted(F_[l], kind, eps, k, net), k)))
    print("network", net, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(STATE / "power_check.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
cols = ["kept", "hop", "hop_excess", "link", "link_excess", "unique", "unique_excess"]
print(R.groupby(["kind", "eps"])[cols].mean().round(2).to_string())
print(R.groupby(["kind", "eps"])[["hop_excess", "link_excess", "unique_excess"]].agg(["min", "max"]).round(2).to_string())
kinds = ["curvature flow", "reversed", "shuffled curvature", "smoothing", "noise", "untrained network step"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for a, (c, t) in zip(ax, (("hop_excess", "paper's hop-distance measure"), ("link_excess", "link length"), ("unique_excess", "link length, share unique to curvature"))):
    for i, q in enumerate(kinds):
        v = R[R.kind == q][c]; a.plot(v, np.full(len(v), i) + np.linspace(-.2, .2, len(v)), "o", ms=3, alpha=.6); a.plot(v.mean(), i, "k|", ms=18)
    a.axvline(0, color="gray", lw=.8); a.set_title(t); a.set_xlabel("value minus matched noise")
ax[0].set_yticks(range(len(kinds)), kinds); ax[0].invert_yaxis()
guard.fig(2, "power_check", fig, "Each dot is one step on untrained features; black bars are means. A useful measure must be clearly negative for the planted curvature flow, positive for the reversed one and near zero for noise.", STATE)
