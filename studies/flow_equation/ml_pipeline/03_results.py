import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 9-13: figures from results/*.csv (written by analyze.py). Nothing is trained or fitted here."""
    import sys
    from pathlib import Path
    import numpy as np, pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent; sys.path.insert(0, str(STATE)); import guard
    RES = STATE.parent / "results"; L, S, B = (pd.read_csv(RES / f) for f in ("layers.csv", "layer_geometry.csv", "bridge.csv"))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "font.size": 9,
                         "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
    C = ["#257de0", "#f47230", "#00b894"]; SF = ["sphere", "torus", "linked_tori", "swiss_roll"]
    T = L[L.state == "trained"]

    N = T[T.arm == "res01"].groupby(["surface", "seed"])[["r2_ricci", "r2_wricci", "r2_task"]].median().reset_index()
    print(N.round(3))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, (c, lab) in enumerate((("r2_ricci", "Ricci"), ("r2_wricci", "Perelman form"), ("r2_task", "task term"))):
        x = np.arange(4) + (i - 1) * .27; m = N.groupby("surface")[c].mean()[SF]
        ax.bar(x, m, .25, color=C[i], label=lab)
        for xi, s in zip(x, SF):
            ax.plot([xi] * 3, N[N.surface == s][c], "o", ms=4, color="#191919", mew=0)
            ax.text(xi, N[N.surface == s][c].max() + .015, f"{m[s]:.1%}", ha="center", fontsize=8)
    ax.axhline(.25, color="#666666", lw=1, ls="--"); ax.text(3.45, .26, "bar for a yes: 25%", ha="right", color="#666666")
    ax.set_xticks(range(4), [s.replace("_", " ") for s in SF]); ax.set_ylabel("share of change explained"); ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, 1.14))
    guard.fig(12, "share_explained", fig, "Trained residual networks with step 0.1. Share of the metric change, after uniform rescaling, that each term explains alone; dots are the 3 seeds, each the median over layers. Both Ricci terms stay far below the 25% bar set in advance.", STATE)

    fig, axs = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
    for ax, s in zip(axs, SF):
        g = T[(T.arm == "res01") & (T.surface == s)].groupby("layer")[["r2_ricci", "r2_wricci", "ceiling"]].mean()
        for c, col, lab in (("r2_ricci", C[0], "Ricci"), ("r2_wricci", C[1], "Perelman form"), ("ceiling", "#9c9c9c", "ceiling for plain Ricci")):
            ax.plot(g.index + 1, g[c], lw=2, color=col, label=lab, ls="--" if c == "ceiling" else "-")
        ax.set_title(s.replace("_", " ")); ax.set_xlabel("layer"); ax.set_ylim(0, .6)
    axs[0].set_ylabel("share of change explained"); axs[0].legend(frameon=False, fontsize=8)
    guard.fig(13, "share_by_layer", fig, "Step-0.1 networks, mean of 3 seeds, layer by layer. The failure is not caused by a few bad layers: neither Ricci term comes close to the ceiling at any depth.", STATE)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for st, col in (("untrained", "#9c9c9c"), ("trained", C[0])):
        g = S[(S.arm == "res01") & (S.state == st)]
        for ax, q in zip(axs, ("K_spread", "density_entropy")):
            for j, (_, h) in enumerate(g.groupby(["surface", "seed"])):
                ax.plot(h.layer, h[q], color=col, lw=1.2, label=st if j == 0 else None)
    axs[0].set_yscale("log"); axs[0].set_title("curvature spread (scaled by area)"); axs[1].set_title("unevenness of the data density")
    for ax in axs: ax.set_xlabel("layer")
    axs[0].legend(frameon=False)
    guard.fig(12, "one_way", fig, "Step-0.1 networks, one line per network. After training, curvature spread and density unevenness grow with depth; a smoothing flow would make them fall.", STATE)

    c = B[(B.k == 50) & (B.kind == "approx_orc") & B.paper_coef.notna()]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2), sharex=True, sharey=True)
    for ax, (arm, lab) in zip(axs, (("plain", "plain"), ("res1", "step 1"), ("res05", "step 0.5"), ("res01", "step 0.1"))):
        g = c[c.arm == arm]; ax.axhline(0, color="#c3c2b7", lw=1); ax.axvline(0, color="#c3c2b7", lw=1)
        ax.scatter(g.paper_coef, g.exact_rank, s=12, color=C[0], alpha=.6, linewidths=0); ax.set_title(lab); ax.set_xlabel("paper's layer coefficient")
        print(arm, "negative paper coef", round((g.paper_coef < 0).mean(), 2), "exact negative", round((g.exact_rank < 0).mean(), 2), "medians", round(g.paper_coef.median(), 3), round(g.exact_rank.median(), 3))
    axs[0].set_ylabel("exact rank correlation")
    guard.fig(12, "graph_vs_exact", fig, "One dot per layer of a trained network. The paper's graph-based coefficient is mostly clearly negative, while the same quantity from exact curvature and exact stretching sits near zero (weakly negative at step 0.1) and does not follow it.", STATE)
    return


if __name__ == "__main__":
    app.run()
