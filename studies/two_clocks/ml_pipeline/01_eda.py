import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 1-3 for Idea 5. Reads raw CIFAR-10 and UNTRAINED networks only; nothing is trained here."""
    import hashlib, os, sys, time
    from pathlib import Path
    import numpy as np, pandas as pd, torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    DATA = Path(os.environ.get("CIFAR_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data")))
    sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard, common as C
    from ricci_metrics import knn_graph, hop_distances, curvature, pearson
    torch.set_num_threads(2)
    return C, DATA, STATE, curvature, guard, hashlib, hop_distances, knn_graph, np, pd, pearson, plt, time, torch


@app.cell
def _(C, DATA, STATE, guard, hashlib, pd):
    X, y = C.load_train(DATA)
    Xo, yo = C.load_cifar(DATA, ["test_batch"])
    _rows, _h = [], {}
    for _s, _X, _y in (("train_file", X, y), ("official_test", Xo, yo)):
        _hash = [hashlib.md5(v.tobytes()).hexdigest() for v in _X]; _h[_s] = set(_hash)
        _f = _X.reshape(len(_X), -1)
        _rows.append(pd.DataFrame({"split": _s, "label": _y, "pixel_mean": _f.mean(1), "pixel_std": _f.std(1),
                                   "red": _X[:, 0].mean((1, 2)), "blue": _X[:, 2].mean((1, 2))}))
        print(_s, _X.shape, "per class", pd.Series(_y).value_counts().sort_index().tolist(), "exact duplicates", len(_hash) - len(_h[_s]))
    print("images in both files:", len(_h["train_file"] & _h["official_test"]))
    manifest = pd.concat(_rows, ignore_index=True)
    _p = guard.profile(manifest, target="label", state_dir=STATE)
    print(_p["traits"]); print("leakage suspects", _p["leakage_suspects"])
    guard.eda_figures(manifest, target="label", state_dir=STATE)
    train, val, probe = C.split_indices(y)
    print("train/val/probe", len(train), len(val), len(probe), "overlap", len(set(train) & set(val)))
    return X, probe, y


@app.cell
def _(C, X, curvature, hop_distances, knn_graph, np, pearson, probe, torch):
    xp = torch.tensor(X[probe] / 255.0, dtype=torch.float32)
    xp = (xp - xp.mean((0, 2, 3), keepdim=True)) / xp.std((0, 2, 3), keepdim=True)

    def step(a, b, k):
        """Layer-type Ricci coefficient for a -> b, and share of neighbours kept."""
        A, B = knn_graph(a, k), knn_graph(b, k)
        deg = A.sum(1); hop = hop_distances(B)
        eta = torch.where(A > 0, hop, torch.zeros(())).sum(1) / deg - 1
        ok = torch.isfinite(eta); s = curvature(A, "approx_orc").sum(1) / deg
        return pearson(s[ok], eta[ok]), float((A * B).sum() / A.sum()), float(ok.float().mean())

    def untrained(arch, seed):
        torch.manual_seed(seed); net = C.make_net(arch).eval()
        with torch.no_grad():
            return [torch.cat(p) for p in zip(*[net.layers(b) for b in xp.split(250)])]

    def jitter(h, size, seed):
        """Structureless change: random noise with the cloud's own covariance. No flow, no learning."""
        g = torch.Generator().manual_seed(seed); c = h - h.mean(0)
        return h + size * (torch.randn(len(h), len(h), generator=g) @ c) / np.sqrt(len(h))
    return jitter, step, untrained, xp


@app.cell
def _(C, jitter, pd, step, time, untrained):
    _r = []; _t0 = time.time()
    for _arch in ("resnet", "plain", "vit"):
        for _seed in range(3):
            _L = untrained(_arch, _seed)
            for _k in (15, 50):
                for _size in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
                    _b = jitter(_L[-1], _size, _seed)
                    _f, _keep, _ok = step(_L[-1], _b, _k); _g, _, _ = step(_b, _L[-1], _k)
                    _r.append(dict(kind="noise", arch=_arch, seed=_seed, k=_k, x=_size, fwd=_f, rev=_g, kept=_keep, used=_ok, cka=C.cka(_L[-1], _b)))
                for _l in range(len(_L) - 1):
                    _f, _keep, _ok = step(_L[_l], _L[_l + 1], _k); _g, _, _ = step(_L[_l + 1], _L[_l], _k)
                    _r.append(dict(kind="depth", arch=_arch, seed=_seed, k=_k, x=_l, fwd=_f, rev=_g, kept=_keep, used=_ok, cka=C.cka(_L[_l], _L[_l + 1])))
    res = pd.DataFrame(_r); print("seconds per coefficient incl. CKA", (time.time() - _t0) / (2 * len(res)))
    pd.set_option("display.width", 200)
    print(res[res.kind == "noise"].groupby(["k", "arch", "x"])[["fwd", "rev", "kept", "used", "cka"]].mean().round(3).to_string())
    print(res[res.kind == "depth"].groupby(["k", "arch"])[["fwd", "rev", "kept", "used", "cka"]].mean().round(3).to_string())
    return (res,)


@app.cell
def _(C, STATE, X, guard, plt, res, y):
    _f, _ax = plt.subplots(1, 10, figsize=(15, 1.9))
    for _c in range(10):
        _ax[_c].imshow(X[y == _c][0].transpose(1, 2, 0)); _ax[_c].axis("off"); _ax[_c].set_title(C.CLASSES[_c], fontsize=9)
    guard.fig(1, "samples", _f, "One raw training image per class. These are the ten classes every network will learn.", STATE)
    _f, _ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for _a, _k in zip(_ax, (15, 50)):
        _d = res[(res.kind == "noise") & (res.k == _k)]
        for _n, _g in _d.groupby("arch"):
            _m = _g.groupby("x")[["kept", "fwd"]].mean(); _a.plot(_m.kept, _m.fwd, "o-", label=f"{_n}, pure noise")
        _a.axhline(0, color="gray", lw=.8); _a.set_xlabel("share of neighbours kept"); _a.set_title(f"k = {_k}")
    _ax[0].set_ylabel("Ricci coefficient"); _ax[0].legend()
    guard.fig(2, "noise_null", _f, "Ricci coefficient when untrained features are only jittered with random noise. Any value here arises with no flow at all, so a real training step has to be more negative than noise that keeps the same share of neighbours.", STATE)
    return


if __name__ == "__main__":
    app.run()
