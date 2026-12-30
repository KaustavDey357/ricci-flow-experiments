import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 1-3. Raw CIFAR-10, the public RobustBench catalogue (numbers only) and UNTRAINED networks."""
    import hashlib, json, os, pickle, sys, time
    from pathlib import Path
    import numpy as np, pandas as pd, torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard
    from preact_resnet import PreActResNet18, flat
    from flow import profile
    torch.set_num_threads(2)
    DATA = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/cifar-10-batches-py"))
    return DATA, PreActResNet18, STATE, flat, guard, hashlib, json, np, pd, pickle, plt, profile, time, torch


@app.cell
def _(DATA, STATE, guard, hashlib, np, pd, pickle):
    def load(names):
        ds = [pickle.load(open(DATA / n, "rb"), encoding="latin1") for n in names]
        return np.concatenate([d["data"] for d in ds]), np.concatenate([np.array(d["labels"]) for d in ds])
    raw = {"train": load([f"data_batch_{i}" for i in range(1, 6)]), "official": load(["test_batch"])}
    rows, h = [], {}
    for _s, (_X, _y) in raw.items():
        h[_s] = [hashlib.md5(v.tobytes()).hexdigest() for v in _X]
        rows.append(pd.DataFrame({"split": _s, "label": _y, "pixel_mean": _X.mean(1), "pixel_std": _X.std(1), "frac_saturated": ((_X == 0) | (_X == 255)).mean(1)}))
        print(_s, _X.shape, _X.dtype, _X.min(), _X.max(), "per class", np.bincount(_y).tolist(), "exact duplicates", len(_X) - len(set(h[_s])))
    print("images in both splits", len(set(h["train"]) & set(h["official"])))
    manifest = pd.concat(rows, ignore_index=True)
    prof = guard.profile(manifest, target="label", state_dir=STATE)
    print(prof["traits"]); print("leakage suspects", prof["leakage_suspects"])
    guard.eda_figures(manifest, target="label", state_dir=STATE)
    return (raw,)


@app.cell
def _(STATE, guard, json, pd, plt):
    info = json.load(open(STATE.parent / "robustbench_cifar10_linf.json"))
    cat = pd.DataFrame([dict(name=p.split("/")[-1][:-5], arch=d.get("architecture"), clean=float(d["clean_acc"]), aa=float(d["autoattack_acc"]), extra=bool(d.get("additional_data"))) for p, d in info.items()])
    fam = {"WideResNet-28-10": "WRN-28-10", "WideResNet-34-10": "WRN-34-10", "ResNet-18": "ResNet-18", "PreActResNet-18": "PreActResNet-18"}
    cat["family"] = cat.arch.map(fam)
    cat.to_csv(STATE / "catalogue.csv", index=False)
    print("models", len(cat))
    for _f, _d in cat.dropna(subset=["family"]).groupby("family"):
        _r = _d[_d.aa > 5]
        print(_f, "n", len(_d), "with robust acc > 5:", len(_r), "robust range", _r.aa.min(), _r.aa.max(), "clean range", _r.clean.min(), _r.clean.max(),
              "spearman(clean, robust) among those", round(_r.clean.corr(_r.aa, method="spearman"), 2), "extra data", int(_r.extra.sum()))
    _fig, _ax = plt.subplots(figsize=(7, 4.6))
    for _f, _d in cat.dropna(subset=["family"]).groupby("family"):
        _ax.scatter(_d.clean, _d.aa, label=f"{_f} ({len(_d)})", s=28)
    _ax.set_xlabel("clean accuracy (%)"); _ax.set_ylabel("robust accuracy, AutoAttack 8/255 (%)"); _ax.legend()
    guard.fig(2, "robustbench_models", _fig, "Public models in the architecture families considered. Only a few have near-zero robustness, so a correlation over all models could rest on those few; the main analysis therefore leaves them out.", STATE)
    return


@app.cell
def _(PreActResNet18, STATE, flat, guard, np, pd, plt, profile, raw, time, torch):
    # How noisy is the flow measure before any training, how far is it from a no-network null, and what does it cost?
    X, y = raw["train"]
    def probe(seed, n):
        rng = np.random.default_rng(seed)
        ix = np.concatenate([rng.choice(np.where(y == c)[0], n // 10, replace=False) for c in range(10)])
        return torch.tensor(X[ix] / 255.0, dtype=torch.float32).view(-1, 3, 32, 32), torch.tensor(y[ix])
    def feats(net_seed, x, grid):
        torch.manual_seed(net_seed)
        net = PreActResNet18()
        net.train()                       # batch statistics, as the running ones are empty before training
        with torch.no_grad():
            parts = [[flat(f, grid) for f in net(b, feats=True)[1]] for b in x.split(250)]
        return [torch.cat(p) for p in zip(*parts)]
    rec, tf, tm = [], [], []
    for _net in range(3):
        for _draw in range(2):
            _x, _y = probe(_draw, 1000)
            _t = time.time(); _f = feats(_net, _x, 4); tf.append(time.time() - _t)
            for _k in (20, 50):
                _t = time.time(); _p = profile(_f, _k, null_seed=0, y=_y); tm.append(time.time() - _t)
                rec += [dict(net=_net, draw=_draw, k=_k, **r) for r in _p]
            print("done", _net, _draw, round(tf[-1], 1), round(tm[-1], 1), flush=True)
    d = pd.DataFrame(rec); d.to_csv(STATE / "untrained_noise.csv", index=False)
    print("seconds: forward 1000 images", round(np.mean(tf), 1), "measurement with null", round(np.mean(tm), 1))
    print(d.groupby("k")[["coef", "null", "excess", "used", "overlap"]].mean().round(3))
    print(d[d.k == 50].groupby("layer")[["coef", "null", "excess", "overlap", "used", "purity"]].mean().round(3))
    for _v in ("coef", "excess"):
        m = d.groupby(["k", "net", "draw"])[_v].mean().reset_index()
        print(_v, "layer mean: SD over image draws", m.groupby(["k", "net"])[_v].std().groupby("k").mean().round(4).to_dict(), "SD over networks", m.groupby(["k", "draw"])[_v].std().groupby("k").mean().round(4).to_dict())
    _x, _y = probe(0, 1000)
    _a, _b = ([r["coef"] for r in profile(feats(0, _x, g), 50)] for g in (4, 8))
    print("maps pooled to 4x4", np.round(_a, 3), "8x8", np.round(_b, 3))
    _fig, _ax = plt.subplots(figsize=(7.5, 4))
    _g = d[d.k == 50].groupby("layer")
    for _v, _lab in (("coef", "untrained network"), ("null", "random noise, no network")):
        _ax.errorbar(_g[_v].mean().index, _g[_v].mean(), yerr=_g[_v].std(), capsize=3, marker="o", label=_lab)
    _ax.axhline(0, color="gray", lw=.8); _ax.set_xlabel("layer step (input, first conv, 8 blocks, pooled output)"); _ax.set_ylabel("layer Ricci coefficient (k = 50)"); _ax.legend()
    guard.fig(2, "untrained_flow", _fig, "Layer Ricci coefficient of an untrained PreAct ResNet-18 against a null that only adds random noise to the same points; bars are SD over 3 networks and 2 image draws. A negative coefficient appears without any learning, so the study has to use the difference from the null.", STATE)
    return


if __name__ == "__main__":
    app.run()
