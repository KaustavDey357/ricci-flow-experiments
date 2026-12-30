import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 4-8: data checks and the fixed split. Nothing is fitted."""
    import sys
    from pathlib import Path
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, numpy as np
    STATE = Path(__file__).resolve().parent
    sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard
    from surfaces import NAMES
    from data import load, SIZES
    BLUE, ORANGE = "#257de0", "#f47230"
    fig, ax = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
    for a, n in zip(ax, NAMES):
        d = load(n); seen = set()
        for part, m in SIZES.items():
            H, y = d[part]["h"], d[part]["y"]
            assert H.shape == (m, 32) and bool(H.isfinite().all()) and set(y.unique().tolist()) == {0., 1.}
            keys = {r.tobytes() for r in H.numpy()}
            assert len(keys) == m and not keys & seen, "duplicate point"
            seen |= keys
        share = [float(d[p]["y"].mean()) for p in SIZES]
        print(n, "class 1 share", [round(s, 3) for s in share])
        x = np.arange(3)
        a.bar(x - .2, [1 - s for s in share], .38, color=BLUE, label="class 0"); a.bar(x + .2, share, .38, color=ORANGE, label="class 1")
        a.set_xticks(x, [f"{p}\n{m:,}" for p, m in SIZES.items()]); a.set_title(n.replace("_", " "))
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    ax[0].set_ylabel("share of points"); ax[0].set_ylim(0, .75); ax[0].legend(frameon=False, loc="upper left", ncols=2)
    guard.fig(4, "split_balance", fig, "Class shares in the training, validation and test points of each surface. The three parts are independent samples with no shared point and nearly the same class balance.", STATE)
    return


if __name__ == "__main__":
    app.run()
