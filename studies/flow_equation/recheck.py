"""Robustness of the main result on saved networks: finer grids, per-jump fits over several layers, shape of the K relation."""
import sys, torch, pandas as pd, numpy as np, math
from pathlib import Path
from surfaces import grid, Embedding, NAMES
from geometry import layer_geometry, to_frame, perelman
from nets import Net
from flowfit import fit_layer
from run import ARMS
torch.set_num_threads(2); HERE = Path(__file__).parent; rows = []
for n in (48, 96, 160):
    for s in NAMES:
        S = grid(s, n)
        for arm in ("res01", "plain"):
            for seed in range(3):
                net = Net(32, **ARMS[arm]).double(); net.load_state_dict(torch.load(HERE / f"results/runs/{s}__{arm}__{seed}.pt"))
                feats, q = net.jets(Embedding()(S["X"])); dq = torch.stack([q[(1, 0)], q[(0, 1)]], -1)
                G = [layer_geometry(F, S["logdet"]) for F in feats]; P = [perelman(g, S["w"]) for g in G]
                spans = [(l, l + 1) for l in range(10)] + [(l, l + 3) for l in range(8)] + [(0, 10)]
                for a, b in spans:
                    f = fit_layer(G[a], G[b]["g"], dq, S["w"])
                    # any smooth function of K (12 bins) instead of a straight line, on the direction-free part
                    tr = to_frame(G[a]["Li"], G[b]["g"] - G[a]["g"]).diagonal(dim1=-2, dim2=-1).mean(-1); w = S["w"]
                    r = torch.argsort(torch.argsort(G[a]["K"])) * 12 // len(tr)
                    m = torch.stack([(w * tr * (r == i)).sum() / (w * (r == i)).sum() for i in range(12)])
                    mu = (w * tr).sum(); anyK = float((w * (m[r] - mu) ** 2).sum() / (w * (tr - mu) ** 2).sum()) * f["ceiling"]
                    rows.append(dict(grid=n, surface=s, arm=arm, seed=seed, start=a, span=b - a, anyK=anyK, **{k: f[k] for k in ("r2_ricci", "a", "r2_wricci", "a_w", "r2_task", "ceiling", "spearman")},
                                     K_spread=float(P[a]["K_spread"]), K_total=float((w * G[a]["f"].exp() * G[a]["K"]).sum() * S["area"] / 2 / math.pi), dens=float(P[a]["density_entropy"]), F=float(P[a]["F_scaled"])))
    print("grid", n, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(HERE / "results/recheck.csv", index=False)
print(R.groupby(["arm", "span", "grid"])[["r2_ricci", "anyK", "r2_wricci", "r2_task", "ceiling", "spearman"]].median().round(4))
print(R[R.span == 1].groupby(["arm", "surface", "grid"]).K_total.agg(["min", "max"]).round(3))
one = R[(R.span == 1)].sort_values("start"); up = lambda x: (np.diff(x) > 0).all()
print(one.groupby(["arm", "grid", "surface", "seed"])[["K_spread", "dens", "F"]].agg(up).groupby(["arm", "grid"]).mean())
