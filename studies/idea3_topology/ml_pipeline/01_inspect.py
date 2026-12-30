import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 1-3 and the split check. Known shapes, raw images, hand-made motions and UNTRAINED networks only."""
    import hashlib, sys, time
    from pathlib import Path
    import numpy as np, pandas as pd, torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard
    from curvature_topology import data, geometry as g, shapes
    from curvature_topology.score import measure
    from neural_networks import DNN
    torch.set_num_threads(2)
    return DNN, STATE, data, g, guard, hashlib, measure, np, pd, plt, shapes, time, torch


@app.cell
def _(STATE, data, guard, hashlib, np, pd):
    _rows = []
    sizes = []
    for _n in data.NAMES:
        Xtr, ytr, Xva, yva = data.load(_n, 900)
        _h = [set(hashlib.md5(v.tobytes()).hexdigest() for v in X) for X in (Xtr, Xva)]
        print(_n, "train", Xtr.shape, "probe", Xva.shape, "class share", ytr.mean().round(3), yva.mean().round(3),
              "duplicates", len(Xtr) - len(_h[0]), len(Xva) - len(_h[1]), "shared", len(_h[0] & _h[1]),
              "missing", int(np.isnan(Xtr).sum() + np.isnan(Xva).sum()))
        sizes.append((_n, len(Xtr), len(Xva)))
        for _s, _X, _y in (("train", Xtr, ytr), ("probe", Xva, yva)):
            _rows.append(pd.DataFrame({"dataset": _n, "part": _s, "label": _y, "norm": np.linalg.norm(_X, axis=1),
                                       "coord_mean": _X.mean(1), "coord_std": _X.std(1)}))
    manifest = pd.concat(_rows, ignore_index=True)
    prof = guard.profile(manifest, target="label", state_dir=STATE)
    print(prof["traits"], "suspects", prof["leakage_suspects"])
    guard.eda_figures(manifest, target="label", state_dir=STATE)
    return (sizes,)


@app.cell
def _(STATE, guard, plt, shapes, sizes):
    _f = plt.figure(figsize=(13, 3.4))
    for _i, _n in enumerate(shapes.SHAPES):
        _X, _y = shapes.make(_n, 1000, 900)
        _ax = _f.add_subplot(1, 4, _i + 1, projection="3d" if _X.shape[1] == 3 else None)
        for _c, _col in ((0, "#2a78d6"), (1, "#eb6834")):
            _ax.scatter(*_X[_y == _c].T, s=3, color=_col, alpha=.5)
        _ax.set_title(_n.replace("_", " ")); _ax.set_aspect("equal")
    guard.fig(1, "shapes", _f, "The four known shapes, one colour per class. Their pieces and loops are known, so the measuring tools can be checked against the truth.", STATE)
    _f, _ax = plt.subplots(figsize=(7, 3))
    _ax.barh([s[0] for s in sizes], [s[1] for s in sizes], color="#2a78d6", label="training")
    _ax.barh([s[0] for s in sizes], [s[2] for s in sizes], left=[s[1] for s in sizes], color="#eb6834", label="held-out, measured")
    _ax.set_xlabel("points"); _ax.legend(frameon=False); _f.tight_layout()
    guard.fig(4, "split_sizes", _f, "Training points and the separate held-out points on which curvature and topology are measured. No point is in both.", STATE)
    return


@app.cell
def _(STATE, guard, measure, np, pd, plt, shapes):
    # Positive controls (we cut the shape ourselves) and a negative control (smooth squash, nothing is cut)
    def motion(kind, seed, steps=9):
        rng = np.random.default_rng(seed)
        if kind == "neck stretched":
            a, b = shapes._sphere(rng, 450) - [1.6, 0, 0], shapes._sphere(rng, 450) + [1.6, 0, 0]
            t = rng.uniform(0, 2 * np.pi, 100)
            X = np.concatenate([a, b, np.stack([rng.uniform(-.7, .7, 100), .1 * np.cos(t), .1 * np.sin(t)], 1)])
        else:
            X, _ = shapes.make("touching_spheres", 1000, seed); X = X - X.mean(0)
        y = (X[:, 0] > 0).astype(int)
        for s in np.linspace(0, 1, steps):
            Z = X.copy()
            if kind == "pulled apart": Z[:, 0] += .8 * s * np.sign(X[:, 0])
            elif kind == "neck stretched": Z[:, 0] += 2.5 * s * np.tanh(X[:, 0] / .03)
            else: Z[:, 0] *= 1 - .4 * s
            yield Z, y
    rows = []
    curves = {}
    for _kind in ("pulled apart", "neck stretched", "smooth squash (no cut)"):
        for _seed in (900, 901, 902):
            _seq = list(motion(_kind, _seed))
            _L, _T = measure([z for z, _ in _seq], _seq[0][1], 10, with_loops=False)
            curves[_kind, _seed] = ([r["pieces"] for r in _L], [r["orc_p1"] for r in _L], [r["orc_min"] for r in _L])
            rows += [{"motion": _kind, "seed": _seed, **t} for t in _T if t["horizon"] == 1]
    ctrl = pd.DataFrame(rows)
    print(ctrl[ctrl.cut > 0][["motion", "seed", "layer", "links", "cut", "auc_orc", "auc_length", "ap_orc", "ap_length", "auc_orc_given_length", "auc_length_given_orc", "auc_orc_lost", "auc_length_lost"]].round(3).to_string())
    print(ctrl.groupby("motion").cut.sum())
    _f, _axs = plt.subplots(2, 3, figsize=(12, 5), sharex=True, sharey="row")
    for (_kind, _seed), (_b, _c, _m) in curves.items():
        _i = ("pulled apart", "neck stretched", "smooth squash (no cut)").index(_kind)
        _axs[0, _i].plot(_b, color="#2a78d6", alpha=.6); _axs[1, _i].plot(_m, color="#eb6834", alpha=.6); _axs[0, _i].set_title(_kind); _axs[1, _i].set_xlabel("step")
    _axs[0, 0].set_ylabel("connected pieces"); _axs[1, 0].set_ylabel("most negative curvature"); _f.tight_layout()
    guard.fig(2, "handmade_cuts", _f, "Shapes we deform by hand, three draws each, to see whether the most negative curvature moves before a known cut.", STATE)
    return


@app.cell
def _(DNN, STATE, data, guard, measure, np, pd, plt, time, torch):
    rows_, lay_ = [], []
    for _n in data.NAMES:
        for _seed in (900, 901, 902):
            _, _, _X, _y = data.load(_n, _seed)
            torch.manual_seed(_seed)
            _F = DNN(_X.shape[1], 25, 8).features(torch.tensor(_X))[:-1]
            for _k in ((10, 25, 50) if _seed == 900 else (25,)):
                _t = time.time(); _L, _T = measure(_F, _y, _k); _t = time.time() - _t
                lay_ += [{"data": _n, "seed": _seed, "k": _k, "sec": _t, **r} for r in _L]
                rows_ += [{"data": _n, "seed": _seed, "k": _k, **r} for r in _T]
    L, T = pd.DataFrame(lay_), pd.DataFrame(rows_)
    L.to_csv(STATE / "untrained_layers.csv", index=False); T.to_csv(STATE / "untrained_links.csv", index=False)
    print("untrained: seconds per network by k", L.groupby("k").sec.mean().round(1).to_dict(), "max duplicates", L.groupby("data").duplicates.max().round(3).to_dict())
    print(L[L.seed == 900][L.k == 25].pivot_table(index="data", columns="layer", values="pieces"))
    for _c in (0, 1): print("loops class", _c); print(L[(L.k == 25)].pivot_table(index="data", columns="layer", values=f"loops_class{_c}").round(1))
    _S = T[(T.horizon == 1)]
    _cols = ["lost_share", "cut", "noise_cut", "lostauc_orc", "noise_lostauc_orc", "lostauc_length", "noise_lostauc_length"] + [c for c in ("auc_orc", "auc_length") if c in _S]
    print(_S.groupby(["data", "k"])[_cols].mean().round(3).to_string())
    _f, _ax = plt.subplots(figsize=(8, 4))
    for _n, _col in zip(data.NAMES, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7")):
        _m = L[(L.k == 25) & (L.data == _n)].groupby("layer").orc_p1.mean(); _ax.plot(_m, color=_col, marker="o", ms=4, label=_n.replace("_", " "))
    _ax.set_xlabel("layer (0 = input)"); _ax.set_ylabel("1st percentile of link curvature"); _ax.legend(frameon=False, fontsize=8); _f.tight_layout()
    guard.fig(2, "untrained_curvature", _f, "Most negative link curvatures in untrained networks (mean of 3, k=25). This is the layer-to-layer movement that appears with no learning at all.", STATE)
    return


if __name__ == "__main__":
    app.run()
