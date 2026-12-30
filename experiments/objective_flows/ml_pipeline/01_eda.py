"""Steps 1-3 for Idea 1. Reads raw CIFAR-10 and UNTRAINED networks only; nothing is trained here.
Run in WSL from the repo root with the project venv. marimo is not installed there, so this is a plain script."""
import hashlib, os, pickle, sys, time
from pathlib import Path
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
STATE = Path(__file__).resolve().parent
sys.path[:0] = [str(STATE), str(STATE.parent), str(STATE.parents[2])]
import guard
import flow_metrics as fm
from backbone import ResNet18
torch.set_num_threads(2)
DATA = Path(os.environ.get("RICCI_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data")))
NAMES = "plane car bird cat deer dog frog horse ship truck".split()


def cifar(files):
    ds = [pickle.load(open(DATA / "cifar-10-batches-py" / f, "rb"), encoding="bytes") for f in files]
    return np.concatenate([d[b"data"] for d in ds]).reshape(-1, 3, 32, 32), np.concatenate([d[b"labels"] for d in ds]).astype(int)


# ---------- step 1: inspection
splits = {"train": cifar([f"data_batch_{i}" for i in range(1, 6)]), "official_test": cifar(["test_batch"])}
rows, hashes = [], {}
for s, (X, y) in splits.items():
    h = [hashlib.md5(v.tobytes()).hexdigest() for v in X]; hashes[s] = set(h)
    f = X.reshape(len(X), -1) / 255.0
    rg, yb = X[:, 0] / 255.0 - X[:, 1] / 255.0, (X[:, 0] / 2 + X[:, 1] / 2) / 255.0 - X[:, 2] / 255.0
    rows.append(pd.DataFrame({"split": s, "label": [NAMES[c] for c in y], "pixel_mean": f.mean(1), "pixel_std": f.std(1),
                              "colourfulness": np.sqrt(rg.std((1, 2)) ** 2 + yb.std((1, 2)) ** 2) + 0.3 * np.sqrt(rg.mean((1, 2)) ** 2 + yb.mean((1, 2)) ** 2)}))
    print(s, X.shape, X.dtype, "range", X.min(), X.max(), "per class", np.bincount(y).tolist(), "exact duplicates", len(h) - len(hashes[s]))
print("images in both train and official test:", len(hashes["train"] & hashes["official_test"]))
man = pd.concat(rows, ignore_index=True)
prof = guard.profile(man, target="label", state_dir=STATE)
print(prof["traits"], "leakage suspects", prof["leakage_suspects"])
guard.eda_figures(man, target="label", state_dir=STATE)
fig, ax = plt.subplots(2, 10, figsize=(14, 3.2))
for c in range(10):
    for r in range(2):
        ax[r, c].imshow(splits["train"][0][np.where(splits["train"][1] == c)[0][r]].transpose(1, 2, 0)); ax[r, c].axis("off")
    ax[0, c].set_title(NAMES[c], fontsize=9)
guard.fig(1, "images", fig, "Two raw training images per class: small 32x32 colour photos, ten balanced classes.", STATE)

# ---------- step 2: what does the Ricci coefficient look like with NO training?
Xtr, ytr = splits["train"]
mean, std = [torch.tensor(v).view(1, 3, 1, 1) for v in ([0.4914, 0.4822, 0.4465], [0.247, 0.2435, 0.2616])]


def probe(n, seed):
    rng = np.random.default_rng(seed)
    ix = np.concatenate([rng.choice(np.where(ytr == c)[0], n // 10, replace=False) for c in range(10)])
    return (torch.tensor(Xtr[ix] / 255.0, dtype=torch.float32) - mean) / std, ytr[ix]


def clouds(net, x, pool):
    """Batch statistics stand in for running ones, which an untrained network does not have yet."""
    net.train()
    parts = [net.clouds(b, pool) for b in x.split(250)]
    return [torch.cat(p) for p in zip(*parts)]


# the fast code must equal the paper's own code
from ricci_coefficients import Ricci_Coefficients
class Wrap:
    def __init__(s, f): s.f = f
    def features(s, _): return [t.numpy() for t in s.f]
x, _ = probe(300, 0); torch.manual_seed(0)
F_ = clouds(ResNet18(16), x, "gap")
g = [fm.knn_graph(f, 15) for f in F_]; d = [fm.hop_distances(a) for a in g]
for kind, name in (("approx_orc", "Approx-Ollivier-Ricci"), ("aug_forman", "Augmented-Forman-Ricci")):
    mine = [fm.coefficient(g[i], fm.node_curvature(g[i], kind), d[i + 1])[0] for i in range(len(g) - 1)]
    print("check against the paper's code,", name, "max abs difference",
          float(np.abs(np.array(mine) - Ricci_Coefficients(Wrap(F_), None, 15).layer_ricci_coefficient(name)).max()))

N, rec, t0 = int(os.environ.get("N", 1000)), [], time.time()
for pool in ("gap", "flat"):
    for net in range(3):
        x, y = probe(N, 100 + net); torch.manual_seed(net)
        F_ = clouds(ResNet18(64), x, pool)
        D2 = [fm.sq_dists(f) for f in F_]
        for k in (10, 25, 50):
            g = [fm.knn_graph(None, k, D) for D in D2]; hops = [fm.hop_distances(a) for a in g]
            for kind in ("approx_orc", "aug_forman"):
                curv = [fm.node_curvature(a, kind) for a in g]
                for i in range(len(g) - 1):
                    c, used = fm.coefficient(g[i], curv[i], hops[i + 1])
                    ov = fm.neighbour_overlap(g[i], g[i + 1])
                    others = [fm.coefficient(g[i], curv[i], hops[j])[0] for j in range(len(g)) if j not in (i, i + 1)]
                    perm = torch.randperm(N)
                    p = fm.coefficient(g[i], curv[i], hops[i + 1][perm][:, perm])[0]
                    r = dict(pool=pool, net=net, k=k, kind=kind, layer=i + 1, coef=c, used=used, overlap=ov,
                             shuffled=float(np.nanmean(others)), permuted=p, curv_mean=float(curv[i].mean()), curv_sd=float(curv[i].std()))
                    if k == 25 and kind == "approx_orc":
                        A, B = fm.jitter_null(F_[i], k, ov, seed=net)
                        r["jitter"], _ = fm.coefficient(A, fm.node_curvature(A, kind), fm.hop_distances(B))
                        r["jitter_overlap"] = fm.neighbour_overlap(A, B)
                    rec.append(r)
        print(pool, net, f"{time.time() - t0:.0f}s", flush=True)
R = pd.DataFrame(rec); R.to_csv(STATE / "untrained_flow.csv", index=False)
pd.set_option("display.width", 200)
print(R.groupby(["pool", "k", "kind"])[["coef", "shuffled", "permuted", "jitter", "used", "overlap"]].mean().round(3))
m = R[(R.k == 25) & (R.kind == "approx_orc")]
print(m.groupby(["pool", "layer"])[["coef", "shuffled", "permuted", "jitter", "overlap", "jitter_overlap", "curv_sd", "used"]].mean().round(3))
print("SD across networks and image draws", m.groupby(["pool", "layer"]).coef.std().groupby("pool").mean().round(3).to_dict())

fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a, pool in zip(ax, ("gap", "flat")):
    q = m[m.pool == pool].groupby("layer")
    for col, lab in (("coef", "untrained network"), ("shuffled", "shuffled layer order"), ("jitter", "same points + random noise"), ("permuted", "images permuted")):
        a.errorbar(q[col].mean().index, q[col].mean(), yerr=q[col].std(), label=lab, capsize=2, marker="o", ms=3)
    a.axhline(0, color="gray", lw=.8); a.set_xlabel("layer step"); a.set_title({"gap": "channel means", "flat": "all activations"}[pool])
ax[0].set_ylabel("layer Ricci coefficient"); ax[0].legend(fontsize=8)
guard.fig(2, "untrained_flow", fig, "Layer Ricci coefficient with no training at all, next to chance-level controls (k=25, 3 networks). Any flow a loss creates must be read relative to these lines, not relative to zero.", STATE)
