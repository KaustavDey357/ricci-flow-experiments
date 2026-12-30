import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Step 12 figures, from results already on disk (validation images only)."""
    import sys, json; from pathlib import Path
    import numpy as np, pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    S = Path(__file__).resolve().parent; sys.path[:0] = [str(S), str(S.parent)]
    import guard; from analyse import R, H, load, match
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#898781", "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#52514e", "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.dpi": 200})
    COL = {"resnet": "#257de0", "plain": "#f47230", "vit": "#00b894"}; NAME = {"resnet": "ResNet-20", "plain": "No shortcuts", "vit": "ViT"}
    return COL, H, NAME, R, S, guard, json, load, match, np, pd, plt


@app.cell
def _(COL, NAME, R, S, guard, json, load, match, np, plt):
    _f, _ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    for _a, _c in zip(_ax, NAME):
        for _s, _m in zip(range(3), "osD"):
            _M, _L, _T = load(_c, _s); _st = json.loads((R / _c / f"seed{_s}/done.json").read_text())["steps"]
            _i, _r, _ = match(_M["cka"][:, -1, -1, :], None)
            _a.plot(range(len(_i)), [_st[j] for j in _i], marker=_m, ms=7, lw=2, color=COL[_c], alpha=[1, .7, .45][_s], label=f"seed {_s}")
        _a.set_yscale("log"); _a.set_title(NAME[_c], loc="left", color="#0b0b0b"); _a.set_xlabel("layer of the trained network"); _a.grid(axis="y", color="#e1e0d9", lw=.6); _a.legend(frameon=False)
    _ax[0].set_ylabel("training step at which the last layer\nlooked most like this layer")
    guard.fig(12, "two_clocks", _f, "For each layer of the trained network, the training step whose last layer resembles it most (CKA). In the ViT deeper layers match steadily later steps. In the convolutional networks most layers share one early step, then the last two or three jump to late steps.", S)
    return


@app.cell
def _(COL, H, NAME, S, guard, pd, plt):
    _u, _g = pd.read_csv(H / "results/sens_unique.csv"), pd.read_csv(H / "results/sens_unique_planted.csv")
    _f, _a = plt.subplots(figsize=(10, 4), layout="constrained")
    _rows = [("Planted curvature flow", lambda c: _g[(_g.plant == "flow") & (_g.cfg == c)].groupby("seed").u.mean()), ("Planted reverse", lambda c: _g[(_g.plant == "reverse") & (_g.cfg == c)].groupby("seed").u.mean()),
             ("Planted smoothing", lambda c: _g[(_g.plant == "smooth .3") & (_g.cfg == c)].groupby("seed").u.mean()), ("Real training steps", lambda c: _u[_u.cfg == c].groupby("seed").u.mean())]
    for _k, (_n, _fn) in enumerate(_rows):
        for _o, _c in zip((.2, 0, -.2), NAME):
            _v = _fn(_c); _a.scatter(_v, [-_k + _o] * len(_v), s=60, color=COL[_c], edgecolor="#ffffff", lw=1.5, label=NAME[_c] if _k == 0 else None, zorder=3)
    _a.axvline(0, color="#898781", lw=1); _a.set_yticks([0, -1, -2, -3], [r[0] for r in _rows]); _a.set_xlabel("curvature effect beyond smoothing and noise (a Ricci flow is clearly negative)"); _a.legend(frameon=False, loc="lower right")
    _a.grid(axis="x", color="#e1e0d9", lw=.6); _a.set_axisbelow(True)
    guard.fig(12, "flow_over_training", _f, "Each dot is one seed. The measure sees a curvature flow planted into trained features, and its reverse, but real training steps sit near zero, so training time does not behave like Ricci flow at the last layer.", S)
    return


if __name__ == "__main__":
    app.run()
