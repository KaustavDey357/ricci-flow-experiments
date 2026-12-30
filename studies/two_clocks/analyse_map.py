"""Depth-time map controls: other seeds' layers, shuffled checkpoints, same layer over time, batch-norm mode, learning rate."""
import json, torch, numpy as np, pandas as pd
from analyse import *
from measure import gram_rows
import common as C, os
X, y = C.load_train(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")); _, _, p = C.split_indices(y); yp = torch.tensor(y[p])
torch.set_num_threads(2); rows = []
def G(c, s, what, yy):
    z = np.load(R / c / f"seed{s}/features.npz"); L = int(z["n_layers"])
    F = [z[f"l{l}"][-1:] for l in range(L)] if what == "layers" else [z[f"l{L-1}"]]
    return gram_rows(F, yy), z["steps"]
for c in ("resnet", "plain", "vit", "resnet_random", "vit_random"):
    for nm, yy in (("cka", None), ("cka_within", yp)):
        lay = [G(c, s, "layers", yy)[0] for s in range(3)]; tim = [G(c, s, "time", yy) for s in range(3)]
        for a in range(3):
            for b in range(3):
                S = (lay[a] @ tim[b][0].T).numpy(); i, r, inn = match(S, tim[b][1])
                rows.append(dict(cfg=c, map=nm, pair="same seed" if a == b else "across seeds", rho=r, interior=inn, best=S[:-1].max(1).mean(), steps=[int(tim[b][1][j]) for j in i]))
d = pd.DataFrame(rows); print(d.groupby(["map", "cfg", "pair"]).agg(rho_mean=("rho", "mean"), rho_min=("rho", "min"), interior_mean=("interior", "mean"), interior_min=("interior", "min"), best=("best", "mean")).round(2).to_string())
print("\nshuffled checkpoints: rho over 1000 orders, 95th percentile")
for c in ("resnet", "plain", "vit"):
    for s in range(3):
        M, L, T = load(c, s); S = M["cka"][:, -1, -1, :]; i, r, _ = match(S, None); g = np.random.default_rng(0)
        v = [match(np.c_[S[:, :1], S[:, 1:][:, g.permutation(T - 1)]], None)[1] for _ in range(1000)]
        print(c, s, "real", round(r, 2), "95th pct", round(np.percentile(v, 95), 2), "p", np.mean(np.array(v) >= r - 1e-9))
print("\nis the match better than the same layer of the untrained network / of the same checkpoint? mean over seeds")
for c in ("resnet", "plain", "vit"):
    A = []
    for s in range(3):
        M, L, T = load(c, s); K = M["cka"]
        A.append([[K[l, -1, -1, 1:].max(), K[l, -1, -1, -1], K[l, -1, l, 0], K[l, -1, -1, 0]] for l in range(L - 1)])
    print(c); print(pd.DataFrame(np.mean(A, 0), columns=["best ckpt of last layer", "final last layer", "same layer untrained", "last layer untrained"]).round(2).T.to_string())
print("\nlearning rate: step matched by each layer (ResNet-20)")
for c in ("resnet_lrlow", "resnet", "resnet_lrhigh", "resnet_constant"):
    for s in range(3):
        M, L, T = load(c, s); st = json.loads((R / c / f"seed{s}/done.json").read_text())["steps"]; i, r, _ = match(M["cka"][:, -1, -1, :], None)
        print(c, s, [st[j] for j in i], "geomean", round(float(np.exp(np.mean([np.log(st[j]) for j in i])))), "rho", round(r, 2))
