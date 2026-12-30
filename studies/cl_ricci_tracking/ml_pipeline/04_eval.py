import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Step 13: where the validation errors sit, by method and by how early the task was learned."""
    import sys
    from pathlib import Path
    import pandas as pd, matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    STATE = Path(__file__).resolve().parent
    sys.path.insert(0, str(STATE))
    import guard
    blue = LinearSegmentedColormap.from_list("b", ["#f4f9ff", "#84b9f3", "#257de0", "#0e3d7e"])
    NAME = {"finetune": "Fine-tuning", "ewc": "EWC", "si": "SI", "lwf": "LwF", "agem": "A-GEM", "er": "Replay", "joint": "Joint"}
    DS = {"mnist": "Split MNIST", "fmnist": "Split Fashion-MNIST", "cifar10": "Split CIFAR-10"}
    S = pd.read_csv(STATE.parent / "results/units.csv")
    E = S[S.stage == 5]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for a, d in zip(ax, DS):
        M = 100 - E[E.dataset == d].groupby(["method", "task"]).acc.mean().unstack().loc[list(NAME)]
        im = a.imshow(M, cmap=blue, vmin=0, vmax=55, aspect="auto")
        for i in range(7):
            for j in range(5):
                a.text(j, i, f"{M.iloc[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if M.iloc[i, j] > 24 else "#191919")
        a.set_xticks(range(5), [f"T{j + 1}" for j in range(5)]); a.set_yticks(range(7), list(NAME.values())); a.set_title(DS[d]); a.tick_params(length=0)
        for sp in a.spines.values(): sp.set_visible(False)
        print(d); print(M.round(1).to_string())
    fig.colorbar(im, ax=ax, label="error after task 5 (%)")
    guard.fig(13, "errors_by_task", fig, "Validation error on each task after all five were learned, mean of 3 seeds; 50% is chance. Errors concentrate on tasks learned early by the methods that forget, not on one hard task shared by all methods.", STATE)
    return


if __name__ == "__main__":
    app.run()
