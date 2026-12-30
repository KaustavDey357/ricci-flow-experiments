import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 4-8: nothing to clean, shared 90/10 split, pixels / 255 (nothing fitted), and what each training arm sees."""
    import hashlib, sys
    from pathlib import Path
    import numpy as np, torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard
    from data import probe, split
    (Xt, yt), (Xv, yv) = split()
    _h = lambda X: {hashlib.md5(x.numpy().tobytes()).hexdigest() for x in X}
    print("train", tuple(Xt.shape), "val", tuple(Xv.shape), "shared images", len(_h(Xt) & _h(Xv)))
    ct, cv = np.bincount(yt), np.bincount(yv); print(ct, cv)
    _a, _b = probe((Xv, yv), 0), probe((Xv, yv), 1); print("probe draws", _a[0].shape, "shared", len(_h(_a[0]) & _h(_b[0])))
    _f, _ax = plt.subplots(figsize=(7.5, 3.6))
    _ax.bar(np.arange(10) - .2, ct, .4, label="training"); _ax.bar(np.arange(10) + .2, cv, .4, label="validation")
    _ax.set_xticks(range(10), "airplane car bird cat deer dog frog horse ship truck".split()); _ax.set_ylabel("images"); _ax.legend()
    guard.fig(4, "split_sizes", _f, "Images per class after the shared 90/10 split. Every class keeps at least 450 validation images, enough for two separate sets of 1,000 balanced images for the flow measurement.", STATE)
    _f, _ax = plt.subplots(2, 6, figsize=(10, 3.6)); torch.manual_seed(0)
    for _i in range(6):
        _x = Xt[_i].float() / 255
        _ax[0, _i].imshow(_x.permute(1, 2, 0)); _ax[1, _i].imshow((_x + .1 * torch.randn_like(_x)).clamp(0, 1).permute(1, 2, 0))
        for _r in range(2): _ax[_r, _i].axis("off")
    guard.fig(8, "noise_arm", _f, "Training images as the standard arm sees them (top) and with the Gaussian noise of the noise arm, SD 0.1 (bottom). The objects stay recognisable, so the task is unchanged.", STATE)
    return


if __name__ == "__main__":
    app.run()
