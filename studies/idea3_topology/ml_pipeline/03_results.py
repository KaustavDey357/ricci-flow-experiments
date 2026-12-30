import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Step 12: one figure from the saved tables (curvature_topology/analyze.py main must have run)."""
    import sys
    from pathlib import Path
    import numpy as np, pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent; sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard
    KEY = ["data", "depth", "width", "seed", "labels"]
    K = pd.read_pickle(STATE.parent / "results/main_links.pd"); L = pd.read_pickle(STATE.parent / "results/main_layers.pd")
    INK, MUTED, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    K = K[K.usable & (K.labels == "true") & (K.state == "after") & (K.horizon == 1)]
    place = K.groupby(KEY)[["torn_auc_orc", "torn_auc_length"]].mean().groupby("data").mean()
    rows = []
    T = L[L.labels == "true"]
    for key, q in T[T.state == "after"].groupby(KEY):
        ref = T[(T.state == "before") & (T.data == key[0]) & (T.depth == key[1]) & (T.width == key[2])].sort_values(KEY + ["layer"])
        sd = np.concatenate([np.diff(v.orc_p1) for _, v in ref.groupby("seed")]).std()
        q = q.sort_values("layer"); s = (-np.diff(q.orc_p1) > 2 * sd)[:-1]
        e = (np.diff(q.pieces) > 0) | (np.diff(q.loops_class0) < 0) | (np.diff(q.loops_class1) < 0)
        rows += [(key[0], a, b) for a, b in zip(s, (e | np.append(e[1:], False))[1:])]
    R = pd.DataFrame(rows, columns=["data", "spike", "change"])
    tab = R.groupby(["data", "spike"]).change.agg(["mean", "size", "sum"]).unstack(); print(tab.to_string())
    f, ax = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#fcfcfb")
    def dumbbell(a, names, first, second, la, lb):
        y = np.arange(len(names))[::-1]
        a.hlines(y, np.minimum(first, second), np.maximum(first, second), color="#c3c2b7", lw=2, zorder=1)
        a.scatter(first, y, s=75, color=BLUE, edgecolor="#fcfcfb", lw=1.5, label=la, zorder=3); a.scatter(second, y, s=75, color=ORANGE, marker="s", edgecolor="#fcfcfb", lw=1.5, label=lb, zorder=2)
        a.set_yticks(y, names); a.set_facecolor("#fcfcfb"); a.grid(axis="x", color="#e1e0d9", lw=.8); a.set_axisbelow(True); a.tick_params(length=0); a.set_ylim(-.6, len(names) - .4)
        a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2)
    nice = {"mnist_1v7": "MNIST 1 vs 7", "cifar_plane_car": "CIFAR plane vs car"}
    nm = lambda ix: [nice.get(i, i.replace("_", " ")) for i in ix]
    dumbbell(ax[0], nm(place.index), place.torn_auc_orc, place.torn_auc_length, "curvature", "link length")
    ax[0].set_xlim(.5, 1); ax[0].set_xlabel("AUC for picking torn links (0.5 = chance)"); ax[0].set_title("Where: length does as well as curvature", loc="left", fontsize=11)
    ids = [d for d in ("linked_rings", "nested_spirals", "ring_in_sphere")]
    m = tab["mean"].loc[ids]; n = tab["size"].loc[ids]
    dumbbell(ax[1], [f"{a}\n({n.loc[d, True]:.0f} spikes{', both equal' if abs(m.loc[d, True] - m.loc[d, False]) < .01 else ''})" for a, d in zip(nm(ids), ids)], m[True], m[False], "after a spike", "after no spike")
    ax[1].set_xlim(0, 1); ax[1].set_xlabel("share followed by a topology change within 2 layers"); ax[1].set_title("When: only the linked rings show it", loc="left", fontsize=11)
    f.tight_layout()
    guard.fig(12, "results", f, "Left: curvature and plain link length pick torn links about equally well (3 seeds, 4 network sizes). Right: topology changes follow curvature spikes clearly only for the linked rings. MNIST, CIFAR and touching spheres have almost no topology changes and are left out on the right.", STATE)
    return


if __name__ == "__main__":
    app.run()
