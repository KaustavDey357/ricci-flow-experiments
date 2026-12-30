import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 1-3. Reads the raw images and an UNTRAINED network only; nothing is trained here.
    Run in WSL from the repo root: python <this file>  (env RICCI_REPO points at the repo)"""
    import hashlib, os, sys, time, warnings
    from pathlib import Path
    import numpy as np, pandas as pd, torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    REPO = Path(os.environ.get("RICCI_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")))
    sys.path[:0] = [str(STATE), str(STATE.parent), str(REPO)]
    import guard
    from cl_data import NAMES, load_raw
    from ricci_metrics import flow_profile
    torch.set_num_threads(4); warnings.filterwarnings("ignore")
    return NAMES, REPO, STATE, flow_profile, guard, hashlib, load_raw, np, pd, plt, time, torch


@app.cell
def _(NAMES, REPO, STATE, guard, hashlib, load_raw, pd):
    raw = {n: load_raw(n, REPO / "data") for n in NAMES}
    rows = []
    for _n, _splits in raw.items():
        _h = {}
        for _s, (_X, _y) in _splits.items():
            _hash = [hashlib.md5(v.tobytes()).hexdigest() for v in _X]
            _h[_s] = set(_hash)
            rows.append(pd.DataFrame({"dataset": _n, "split": _s, "task": _y // 2 + 1, "class_in_task": _y % 2,
                                      "pixel_mean": _X.mean(1), "pixel_std": _X.std(1), "frac_zero": (_X == 0).mean(1)}))
            print(_n, _s, _X.shape, "per class", pd.Series(_y).value_counts().sort_index().tolist(), "exact duplicates", len(_hash) - len(_h[_s]))
        print(_n, "images in both train and official test:", len(_h["train"] & _h["official_test"]))
    manifest = pd.concat(rows, ignore_index=True)
    prof = guard.profile(manifest, target="class_in_task", state_dir=STATE)
    print(prof["traits"]); print("leakage suspects", prof["leakage_suspects"])
    guard.eda_figures(manifest, target="class_in_task", state_dir=STATE)
    return (raw,)


@app.cell
def _(np, torch):
    def probe(raw, name, task, seed, per_class=500):
        """Balanced probe images for one task, drawn from the training file only."""
        X, y = raw[name]["train"]
        rng = np.random.default_rng(seed)
        ix = np.concatenate([rng.choice(np.where(y == 2 * task + c)[0], per_class, replace=False) for c in (0, 1)])
        return torch.tensor(X[ix] / 255.0, dtype=torch.float32), torch.tensor(y[ix] % 2)

    def untrained_features(x, seed, width=25, depth=8):
        torch.manual_seed(seed)
        if x.shape[1] == 3072:   # CIFAR uses the repo's small CNN, the others the width-25 MLP
            from ricci_training import FlowCNN
            with torch.no_grad():
                return [f.clone() for f in FlowCNN(3072).hidden_features(x)]
        dims = [x.shape[1]] + [width] * depth
        out = [x]
        for a, b in zip(dims[:-1], dims[1:]):
            x = torch.relu(torch.nn.Linear(a, b)(x)).detach()
            out.append(x)
        return out
    return probe, untrained_features


@app.cell
def _(flow_profile, np, probe, raw, time, untrained_features):
    # Does the fast version equal the repo's own code?
    from ricci_coefficients import Ricci_Coefficients

    class _Wrap:
        def __init__(self, f): self.f = f
        def features(self, _): return [t.numpy() for t in self.f]

    for _name in raw:
        _x, _y = probe(raw, _name, 0, 0, per_class=200)
        _f = untrained_features(_x, 0)
        _t = time.time(); _fast = flow_profile(_f, 20); _tf = time.time() - _t
        for _kind, _repo in (("approx_orc", "Approx-Ollivier-Ricci"), ("aug_forman", "Augmented-Forman-Ricci")):
            _ref = Ricci_Coefficients(_Wrap(_f), None, 20).layer_ricci_coefficient(_repo)
            print("check", _name, _kind, "max abs difference from repo:", float(np.nanmax(np.abs(np.array(_fast[f"coef_{_kind}"]) - _ref))))
    return


@app.cell
def _(flow_profile, pd, probe, raw, time, untrained_features):
    # Before training: how noisy is the measurement itself?
    rec = []
    _t = time.time(); _c = 0
    for _name in raw:
        for _k in (15, 50):
            for _net in range(3):
                for _draw in range(3):
                    for _task in range(5):
                        _x, _y = probe(raw, _name, _task, 100 + _draw)
                        _p = flow_profile(untrained_features(_x, _net), _k, y=_y); _c += 1
                        for _l in range(len(_p["nodes_used"])):
                            rec.append(dict(dataset=_name, k=_k, net=_net, draw=_draw, task=_task + 1, layer=_l + 1,
                                            coef=_p["coef_approx_orc"][_l], forman=_p["coef_aug_forman"][_l], used=_p["nodes_used"][_l],
                                            purity0=_p["same_class_edges"][0]))
    noise = pd.DataFrame(rec)
    print(f"seconds per measurement {(time.time() - _t) / _c:.2f}")
    g = noise.groupby(["dataset", "k"])
    print(g[["coef", "forman", "used", "purity0"]].mean().round(3))
    print("share of undefined coefficients", g["coef"].apply(lambda s: s.isna().mean()).round(3).to_dict())
    print("SD across probe draws", noise.groupby(["dataset", "k", "net", "task", "layer"])["coef"].std().groupby(["dataset", "k"]).mean().round(3).to_dict())
    print("SD across random nets", noise.groupby(["dataset", "k", "draw", "task", "layer"])["coef"].std().groupby(["dataset", "k"]).mean().round(3).to_dict())
    print(noise[noise.k == 50].groupby(["dataset", "task"])[["purity0", "coef"]].mean().round(3))
    return (noise,)


@app.cell
def _(NAMES, STATE, guard, noise, np, plt, raw):
    _f, _ax = plt.subplots(3, 10, figsize=(15, 5.2))
    for _r, _n in enumerate(NAMES):
        _X, _y = raw[_n]["train"]
        for _c in range(10):
            _im = _X[np.where(_y == _c)[0][0]]
            _im = _im.reshape(28, 28) if len(_im) == 784 else _im.reshape(32, 32, 3)
            _ax[_r, _c].imshow(_im, cmap="gray"); _ax[_r, _c].axis("off"); _ax[_r, _c].set_title(f"T{_c // 2 + 1} {NAMES[_n][_c]}", fontsize=9)
    guard.fig(1, "tasks", _f, "One raw image per class. Each neighbouring pair of classes is one task, learned in the order T1 to T5.", STATE)

    _f, _ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for _a, _n in zip(_ax, NAMES):
        _d = noise[(noise.dataset == _n) & (noise.k == 50)]
        for _t in range(1, 6):
            _m = _d[_d.task == _t].groupby("layer")["coef"]
            _a.errorbar(_m.mean().index, _m.mean(), yerr=_m.std(), label=f"T{_t}", capsize=2)
        _a.axhline(0, color="gray", lw=.8); _a.set_title(f"{_n}, untrained network"); _a.set_xlabel("layer")
    _ax[0].set_ylabel("layer Ricci coefficient (approx-Ollivier, k=50)"); _ax[0].legend()
    guard.fig(2, "untrained_flow", _f, "Layer Ricci coefficients of untrained networks, bars are SD over 3 networks and 3 probe draws. This is the starting level and the noise that any change during continual learning has to exceed.", STATE)
    return


if __name__ == "__main__":
    app.run()
