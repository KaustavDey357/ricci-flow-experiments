"""Measurements for one finished run (CPU, resumable): python measure.py results/final/resnet/seed0
features.npz  probe features of every layer and checkpoint;  flow.csv  flow tests;  maps.npz  depth-time similarity."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import common as C
from flow_test import *
torch.set_num_threads(2); HERE = Path(__file__).resolve().parent


def features(run, y, X, probe):
    p = run / "features.npz"
    if not p.exists():
        a = json.loads((run / "done.json").read_text())["args"]; ck = torch.load(run / "ckpt.pt")
        st = json.loads((HERE / "ml_pipeline/pixel_stats.json").read_text())
        x = (torch.tensor(X[probe]).float() / 255 - torch.tensor(st["mean"]).view(1, 3, 1, 1)) / torch.tensor(st["std"]).view(1, 3, 1, 1)
        net = C.make_net(a["arch"]); net.eval(); out = []
        for s in sorted(ck):
            net.load_state_dict(ck[s])
            with torch.no_grad(): out.append([torch.cat(q).numpy() for q in zip(*[net.layers(b) for b in x.split(250)])])
        L = len(out[0])
        np.savez(run / "features.tmp.npz", steps=sorted(ck), n_layers=L, **{f"l{l}": np.stack([o[l] for o in out]) for l in range(L)})
        os.replace(run / "features.tmp.npz", p)
    z = np.load(p); return z["steps"], [z[f"l{l}"] for l in range(int(z["n_layers"]))]   # l -> (checkpoint, image, unit)


def flow(run, steps, F, y):
    p = run / "flow.csv"; rows = pd.read_csv(p).to_dict("records") if p.exists() else []
    have = {(r["clock"], r["k"], r["at"]) for r in rows}; T, L = len(steps), len(F)
    for k in (50, 15):
        for clock, n in (("training", T - 1), ("depth", L - 1), ("depth_untrained", L - 1)):
            for q in range(n):
                if (clock, k, q) in have: continue
                a, b = (F[-1][q], F[-1][q + 1]) if clock == "training" else (F[q][0 if "un" in clock else -1], F[q + 1][0 if "un" in clock else -1])
                a, b = torch.tensor(a), torch.tensor(b)
                try: r = {**flow_test(a, b, k), **edge_test(a, b, k), **beyond_test(a, b, k, y)}
                except Exception as e: r = {"error": repr(e)[:200]}
                rows.append(dict(clock=clock, k=k, at=q, step=int(steps[q]), **r)); pd.DataFrame(rows).to_csv(str(p) + ".tmp", index=False); os.replace(str(p) + ".tmp", p)


def gram_rows(F, y=None):
    """Unit-length upper triangles of bias-corrected centred Gram matrices: row i times row j is their CKA."""
    iu = torch.triu_indices(F[0].shape[1], F[0].shape[1], 1); out = []
    for layer in F:
        for h in layer:
            h = torch.tensor(h).double()
            if y is not None: h = h - torch.stack([h[y == c].mean(0) for c in range(10)])[y]
            v = C.centred_gram(h)[iu[0], iu[1]]; out.append((v / v.norm().clamp(min=1e-30)).float())
    return torch.stack(out)


def maps(run, F, y):
    p = run / "maps.npz"
    if p.exists(): return
    d = {}
    for name, yy in (("cka", None), ("cka_within", y)):
        G = gram_rows(F, yy); d[name] = (G @ G.T).numpy().astype(np.float32); del G
    S = []
    for layer in F:
        for h in layer:
            A = knn_graph(torch.tensor(h), 50); S.append(torch.sort(curvature(A, "approx_orc").sum(1) / A.sum(1)).values)
    S = torch.stack(S); d["curv_dist"] = torch.cdist(S, S, p=1).div(S.shape[1]).numpy()
    np.savez_compressed(run / "maps.tmp.npz", n_layers=len(F), n_ckpt=len(F[0]), **d); os.replace(run / "maps.tmp.npz", p)   # index = layer * n_ckpt + checkpoint


if __name__ == "__main__":
    X, y = C.load_train(os.environ.get("CIFAR_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data"))); _, _, probe = C.split_indices(y); yp = torch.tensor(y[probe])
    for r in sys.argv[1:]:
        run = (HERE / r).resolve(); steps, F = features(run, y, X, probe); maps(run, F, yp); flow(run, steps, F, yp); print("measured", r, flush=True)
