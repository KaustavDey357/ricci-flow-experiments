import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Step 12: figures from the finished runs (validation images). Needs ../results/units.csv (analyse.py)."""
    import sys
    from pathlib import Path
    import pandas as pd, matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    sys.path.insert(0, str(STATE))
    import guard
    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True})
    COL = {"finetune": "#f47230", "lwf": "#00b894", "joint": "#257de0"}
    NAME = {"finetune": "Fine-tuning", "ewc": "EWC", "si": "SI", "lwf": "LwF", "agem": "A-GEM", "er": "Replay", "joint": "Joint"}
    DS = {"mnist": "Split MNIST", "fmnist": "Split Fashion-MNIST", "cifar10": "Split CIFAR-10"}
    S = pd.read_csv(STATE.parent / "results/units.csv")
    E = S[(S.stage == 5) & (S.task < 5)]
    run = E.groupby(["dataset", "method", "seed"])[["forget", "drift_k50_approx_orc", "cka_change"]].mean().reset_index()

    off = {("mnist", 0): {"er": (6, 8), "agem": (7, -4), "lwf": (-7, 8), "joint": (7, -12), "si": (-6, 8), "ewc": (-8, -14)},
           ("fmnist", 0): {"er": (7, 6), "lwf": (-7, 8), "joint": (7, -12)}, ("cifar10", 0): {"er": (-8, 6), "lwf": (-7, 8), "joint": (7, -12), "si": (-6, -15), "ewc": (6, 7)},
           ("mnist", 1): {"lwf": (-4, 9), "joint": (7, -12), "er": (7, 5), "agem": (7, -4)}, ("fmnist", 1): {"er": (7, 4), "lwf": (8, 5), "joint": (-4, -14), "ewc": (7, 5)},
           ("cifar10", 1): {"si": (-6, -2), "ewc": (-4, 9), "lwf": (9, 6), "joint": (8, -11)}}
    fig, ax = plt.subplots(2, 3, figsize=(13, 8), sharey=True)
    for c, d in enumerate(DS):
        for r, (x, lab) in enumerate((("drift_k50_approx_orc", "Ricci-flow change on old tasks (SDs)"), ("cka_change", "representation change, 1 - CKA"))):
            a = ax[r, c]; q = run[run.dataset == d]
            for m in NAME:
                g = q[q.method == m]; col = COL.get(m, "#8c8c8c")
                a.scatter(g[x], g.forget, s=16, color=col, alpha=.45, lw=0)
                a.scatter(g[x].mean(), g.forget.mean(), s=90, color=col, edgecolor="white", lw=1.5, zorder=3)
                o = off[(d, r)].get(m, (7, 5))
                a.annotate(NAME[m], (g[x].mean(), g.forget.mean()), xytext=o, textcoords="offset points", fontsize=9, color=INK, ha="right" if o[0] < 0 else "left", zorder=4)
            a.set_xlabel(lab); a.set_xlim(left=0)
            if r == 0: a.set_title(DS[d], color=INK)
            if c == 0: a.set_ylabel("forgetting (accuracy points lost)")
    fig.suptitle("Ricci-flow change (top) tracks forgetting more loosely than CKA, a standard similarity measure (bottom)\nlarge dot: mean of 3 seeds; small dots: seeds", fontsize=11)
    fig.tight_layout()
    guard.fig(12, "flow_vs_forgetting", fig, "Each method's average change on old tasks against how much it forgot. Joint training forgets nothing although its Ricci flow moves about as much as several methods that do forget; a plain similarity measure (CKA) orders the methods better.", STATE)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    S["age"] = S.stage - S.task
    for a, d in zip(ax, DS):
        for m, col in COL.items():
            g = S[(S.dataset == d) & (S.method == m) & (S.age > 0)].groupby(["seed", "age"]).drift_k50_approx_orc.mean().unstack("seed")
            a.plot(g.index, g.mean(axis=1), color=col, lw=2, marker="o", ms=6, label=NAME[m])
            a.fill_between(g.index, g.min(axis=1), g.max(axis=1), color=col, alpha=.13, lw=0)
        a.set_title(DS[d], color=INK); a.set_xticks([1, 2, 3, 4]); a.set_xlabel("tasks learned since"); a.set_ylim(bottom=0)
    ax[0].set_ylabel("Ricci-flow change (SDs)"); ax[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Four tasks later, Ricci flow on an old task has moved as far without forgetting (LwF, joint) as with it (band: range over 3 seeds)", fontsize=11)
    fig.tight_layout()
    guard.fig(12, "flow_over_tasks", fig, "Change of Ricci flow on an old task by how many tasks were learned since. Fine-tuning moves it most right after the next task; by four tasks later LwF and joint training have moved it just as far, although they forget little or nothing.", STATE)
    return


if __name__ == "__main__":
    app.run()
