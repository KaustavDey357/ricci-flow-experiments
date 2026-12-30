import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 4-8: the frozen split. Nothing is fitted except per-channel pixel statistics of the training images."""
    import os, sys, json
    from pathlib import Path
    import numpy as np
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = Path(__file__).resolve().parent; sys.path[:0] = [str(S), str(S.parent)]
    import guard, common as C
    X, y = C.load_train(os.environ.get("CIFAR_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data")))
    tr, va, pr = C.split_indices(y)
    assert not set(tr) & set(va) and set(pr) <= set(va) and len(pr) == 1000
    xt = X[tr] / 255.0
    stats = {"mean": xt.mean((0, 2, 3)).tolist(), "std": xt.std((0, 2, 3)).tolist()}
    (S / "pixel_stats.json").write_text(json.dumps(stats)); print(stats)
    f, ax = plt.subplots(figsize=(9, 3.5)); b = np.zeros(10)
    for n, i in (("training", tr), ("validation (rest)", np.setdiff1d(va, pr)), ("probe images", pr)):
        c = np.bincount(y[i], minlength=10); ax.bar(C.CLASSES, c, bottom=b, label=n); b += c; print(n, c.tolist())
    ax.legend(loc="lower right"); ax.set_ylabel("images")
    guard.fig(4, "split_sizes", f, "Images per class after the split. Each class keeps about 4,500 training images, and the 1,000 probe images are balanced and never trained on.", S)
    return


if __name__ == "__main__":
    app.run()
