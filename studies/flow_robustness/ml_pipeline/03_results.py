import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 9-13 on validation images: Parts B, C, D, and the figure for Part A. Reads saved measurements only."""
    import json, os, sys
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy.stats import rankdata, spearmanr
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent; H = STATE.parent; RES = H / "results"
    sys.path[:0] = [str(STATE), str(H)]
    import guard
    RUNS = Path(__file__).resolve().parents[3] / "runs" / "flow_robustness"
    ARMS = {"standard": "standard", "noise": "noise added", "adv4": "adversarial 4/255", "adv8": "adversarial 8/255"}
    COL = dict(zip(ARMS, ("#4269d0", "#97bbf5", "#efb118", "#ff725c")))
    pd.set_option("display.width", 220)
    return ARMS, COL, RES, RUNS, STATE, guard, json, np, pd, plt, rankdata, spearmanr


@app.cell
def _(ARMS, RES, RUNS, json, np, pd):
    rows = []
    for _p in sorted((RES / "b").glob("flow_*_e*.json")):
        _j = json.load(open(_p)); _d = pd.DataFrame(_j["rows"]); _arm, _s = _j["run"].split("_s")
        _o = _d[(_d.k == 50) & (_d.kind == "approx_orc")]; _L = _o.layer.max(); _late = _o[_o.layer > _L - round(_L / 3)]
        _r = dict(arm=_arm, seed=int(_s), epoch=_j["epoch"], flow=_o.unique_excess.mean(), flow_late=_late.unique_excess.mean(), hop=_o.hop_excess.mean(), hop_raw=_o.hop.mean(),
                  curv_sd_late=_late.edge_curv_sd.mean(), purity=_o[_o.layer == _L].purity.mean(), draw_gap=float(np.diff(_o.groupby("draw").unique_excess.mean())[0]))
        if _j["epoch"] == 30:
            _r |= dict(flow_k20=_d[_d.k == 20].unique_excess.mean(), forman=_d[_d.kind == "aug_forman"]["unique"].mean())
        rows.append(_r)
    b = pd.DataFrame(rows)
    sc = pd.DataFrame([dict(arm=j["arm"], seed=j["seed"], **j["scores"]) for j in (json.load(open(p)) for p in RUNS.glob("*_s[012]/done.json"))])
    end = b[b.epoch == 30].merge(sc, on=["arm", "seed"]); _m = [c for c in end.columns if c not in ("arm", "seed", "epoch")]
    print(end.groupby("arm").size().to_dict()); print(end.groupby("arm")[_m].mean().loc[[a for a in ARMS if a in set(end.arm)]].round(3).T)
    print("seed SD of flow", end.groupby("arm").flow.std().round(4).to_dict(), "gap between image draws", round(end.draw_gap.abs().mean(), 4))
    for _v in ("flow", "flow_late", "flow_k20", "forman", "hop", "curv_sd_late"):
        _p = end.pivot(index="seed", columns="arm", values=_v)
        for _a in ("noise", "adv4", "adv8"):
            if _a in _p: print(f"{_v:13s} {_a:6s} minus standard per seed", (_p[_a] - _p["standard"]).round(4).tolist())
    end.to_csv(RES / "part_b_end.csv", index=False)
    return b, end


@app.cell
def _(b, np):
    # Is it robustness, or just how well the classes are separated? Standard networks at the point of training where their
    # class separation is closest to that of the finished 8/255 network of the same seed.
    for _s in sorted(b.seed.unique()):
        for _a in ("adv8", "adv4", "noise"):
            _f = b[(b.seed == _s) & (b.arm == _a) & (b.epoch == 30)]
            if len(_f):
                _t = b[(b.seed == _s) & (b.arm == "standard") & (b.epoch > 0)]; _n = _t.iloc[(_t.purity - _f.purity.iloc[0]).abs().argsort().iloc[0]]
                print(f"seed {_s} {_a}: purity {_f.purity.iloc[0]:.2f} flow {_f.flow.iloc[0]:+.3f} | standard at epoch {_n.epoch}: purity {_n.purity:.2f} flow {_n.flow:+.3f}")
    return


@app.cell
def _(ARMS, RES, np, pd, rankdata, spearmanr):
    # Part C: does weak local flow go with a smaller fooling attack, given margin and neighbour purity?
    def part(x, y, Z):
        M = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z]); r = lambda v: (lambda q: q - M @ np.linalg.lstsq(M, q, rcond=None)[0])(rankdata(v))
        return float(np.corrcoef(r(x), r(y))[0, 1])
    _rec = []
    for _p in sorted((RES / "c").glob("attack_*.npz")):
        _n = _p.stem[7:]; _l = RES / "c" / f"local_{_n}.npz"
        if not _l.exists(): continue
        _a, _z = np.load(_p)["smallest"], np.load(_l); _ok = _a > 0; _f = _z["local"].mean(0)
        _x, _y = -_f[_ok], _a[_ok]; _Z = [_z["margin"][_ok], _z["purity"][_ok]]
        _g = np.random.default_rng(0); _bt = []
        for _ in range(500):
            _i = _g.integers(0, len(_x), len(_x)); _bt.append(part(_x[_i], _y[_i], [q[_i] for q in _Z]))
        _rec.append(dict(net=_n, n=int(_ok.sum()), agreement=np.corrcoef(_z["local"])[0, 1], plain=spearmanr(_x, _y)[0], margin=spearmanr(_Z[0], _y)[0], purity=spearmanr(_Z[1], _y)[0],
                         partial=part(_x, _y, _Z), lo=np.quantile(_bt, .025), hi=np.quantile(_bt, .975), fooled_at_1=float((_y == 1).mean()), never=float((_y == 99).mean())))
    c = pd.DataFrame(_rec)
    if len(c): print(c.round(3).to_string()); c.to_csv(RES / "part_c.csv", index=False)
    return (c,)


@app.cell
def _(RES, json, pd):
    d = pd.DataFrame([{k: j[k] for k in ("run", "jac", "change")} for j in (json.load(open(p)) for p in sorted((RES / "d").glob("*_s[012].json")))])
    if len(d):
        d["arm"] = d.run.str.split("_s").str[0]; print(d.groupby("arm")[["jac", "change"]].agg(["mean", "std", "count"]).round(3)); d.to_csv(RES / "part_d.csv", index=False)
    return (d,)


@app.cell
def _(ARMS, COL, RES, STATE, b, c, end, guard, np, pd, plt):
    _a = pd.read_csv(RES / "part_a_models.csv"); _f, _ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for _x, _n in zip(_ax, ("WRN-28-10", "WRN-34-10")):
        _q = _a[_a.family == _n]; _s = _x.scatter(_q.flow, _q.aa, c=_q.clean, cmap="viridis", vmin=83, vmax=95, s=40); _x.set_title(f"{_n} ({len(_q)} models)"); _x.axvline(0, color="gray", lw=.7)
        _x.set_xlabel("flow (more negative = stronger)")
    _ax[0].set_ylabel("robust accuracy, AutoAttack 8/255 (%)"); _f.colorbar(_s, ax=_ax, label="clean accuracy (%)")
    guard.fig(12, "public_models", _f, "Flow strength against published robust accuracy for 32 public models. The expected link (robust models further left) does not repeat across the two architecture groups, and the one non-robust model has the strongest flow.", STATE)
    _f, _ax = plt.subplots(1, 2, figsize=(11, 4))
    for _k, _l in ARMS.items():
        _q = b[b.arm == _k].groupby("epoch").flow
        _ax[0].errorbar(np.arange(len(_q)), _q.mean(), yerr=_q.std(), marker="o", ms=4, capsize=2, color=COL[_k], label=_l)
        _e = end[end.arm == _k]; _ax[1].scatter(_e.flow, 100 * _e.pgd20_8, color=COL[_k], s=45, label=_l)
    _ax[0].set_xticks(range(10), sorted(b.epoch.unique())); _ax[0].set_xlabel("epoch"); _ax[0].set_ylabel("flow (more negative = stronger)"); _ax[0].axhline(0, color="gray", lw=.7); _ax[0].legend()
    _ax[1].set_xlabel("flow at the end of training"); _ax[1].set_ylabel("accuracy under PGD-20 at 8/255 (%)")
    guard.fig(12, "controlled_training", _f, "Left: flow during training, mean and SD over seeds. Right: flow and robust accuracy of each finished network. Standard training ends with the strongest flow and no robustness; stronger adversarial training ends with flow near zero.", STATE)
    if len(c):
        _f, _x = plt.subplots(figsize=(8, 4.5)); _y = np.arange(len(c))
        _x.errorbar(c.partial, _y, xerr=[c.partial - c.lo, c.hi - c.partial], fmt="o", capsize=3); _x.axvline(0, color="gray", lw=.7); _x.set_yticks(_y, c.net); _x.set_xlabel("partial rank correlation: stronger local flow and larger attack needed")
        guard.fig(13, "single_images", _f, "For each network, whether images with stronger local flow need a larger attack, once confidence margin and neighbour purity are held fixed. Bars are 95% bootstrap intervals; zero means no extra information.", STATE)
    return


if __name__ == "__main__":
    app.run()
