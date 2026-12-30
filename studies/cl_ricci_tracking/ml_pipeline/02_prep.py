import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 4-8: cleaning checks, split, fixed scaling. Nothing is fitted."""
    import os, sys
    from pathlib import Path
    import numpy as np, matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    REPO = Path(os.environ.get("RICCI_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")))
    sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard
    from cl_data import NAMES, load_raw, task_split
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, n in zip(ax, NAMES):
        X, y = load_raw(n, REPO / "data")["train"]
        T = task_split(y)
        assert X.dtype == np.uint8 and set(np.unique(y)) == set(range(10))
        tr, va = np.concatenate([t[0] for t in T]), np.concatenate([t[1] for t in T])
        assert not set(tr) & set(va) and len(tr) + len(va) == len(y)
        key = lambda ix: {X[i].tobytes() for i in ix}
        assert not key(va) & key(tr), "identical image on both sides of the split"
        print(n, "train", [len(t[0]) for t in T], "val", [len(t[1]) for t in T], "probe", [len(t[2]) for t in T], "val class share", [round(float((y[t[1]] % 2).mean()), 3) for t in T], "pixel range", X.min(), X.max())
        pos = np.arange(5)
        a.bar(pos - .2, [len(t[0]) for t in T], .4, label="training"); a.bar(pos + .2, [len(t[1]) for t in T], .4, label="validation")
        a.set_xticks(pos, [f"T{i + 1}" for i in range(5)]); a.set_title(n); a.set_ylabel("images")
    ax[0].legend()
    guard.fig(4, "split_sizes", fig, "Training and validation images per task after the shared 90/10 split. Every task keeps about 1,000 or more validation images, enough for accuracy within about 1 to 2 points.", STATE)
    return


if __name__ == "__main__":
    app.run()
