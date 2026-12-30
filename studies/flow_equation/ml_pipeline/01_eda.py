import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    """Steps 1-2. Generated surfaces and UNTRAINED networks only; nothing is trained here."""
    import sys, math
    from pathlib import Path
    import numpy as np, pandas as pd, torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STATE = Path(__file__).resolve().parent
    sys.path[:0] = [str(STATE), str(STATE.parent)]
    import guard
    from surfaces import NAMES, grid, sample, Embedding
    from geometry import layer_geometry, metric_jet
    from jets import var
    import surfaces
    from nets import Net
    from flowfit import analyse
    from graphcurv import knn, node_curvature, ball_ollivier, spearman
    torch.set_num_threads(2)
    BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.size": 9})
    emb = Embedding()

    # ---- step 1: manifest of training points ----
    rows, pts = [], {}
    for i, n in enumerate(NAMES):
        u, v, X, y, part = sample(n, 2000, 10 + i); pts[n] = (u, v, X, y, part)
        rows.append(pd.DataFrame({"surface": n, "label": y.int().numpy(), "x": X[:, 0].numpy(), "y": X[:, 1].numpy(), "z": X[:, 2].numpy()}))
    df = pd.concat(rows, ignore_index=True)
    prof = guard.profile(df, target="label", state_dir=STATE)
    print(prof["traits"]); print("leakage", prof["leakage_suspects"])
    print(df.groupby("surface").label.agg(["size", "mean"]), "duplicates", df.duplicated().sum())
    guard.eda_figures(df, target="label", state_dir=STATE)

    fig = plt.figure(figsize=(13, 3.6))
    for i, n in enumerate(NAMES):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d"); _, _, X, y, _ = pts[n]
        for c, col in ((0, BLUE), (1, ORANGE)):
            ax.scatter(*X[y == c].T.numpy(), s=3, color=col, label=f"class {c}", linewidths=0)
        ax.set_title(n.replace("_", " ")); ax.set_axis_off(); ax.set_box_aspect(np.ptp(X.numpy(), axis=0))
    fig.axes[0].legend(markerscale=4, frameon=False, loc="lower left")
    guard.fig(1, "surfaces", fig, "The four data surfaces, 2,000 sampled points each, coloured by class. Each class pattern winds around the surface, so the network has to bend the surface to separate the classes.", STATE)

    # ---- step 2: exact curvature before and after the embedding ----
    fig, axs = plt.subplots(1, 4, figsize=(13, 3))
    for ax, n in zip(axs, NAMES):
        s = grid(n); a = layer_geometry(s["X"], s["logdet"]); b = layer_geometry(emb(s["X"]), s["logdet"])
        rng = (min(a["K"].min(), b["K"].min()).item() - .1, max(a["K"].max(), b["K"].max()).item() + .1)
        for g, col, lab in ((a, BLUE, "original"), (b, ORANGE, "after embedding")):
            ax.hist(g["K"].numpy(), bins=50, range=rng, weights=s["w"].numpy(), histtype="step", lw=2, color=col, label=lab)
        ax.set_title(n.replace("_", " ")); ax.set_xlabel("Gaussian curvature")
        print(n, "area change by embedding", round(float((s["w"] * b["f"].exp()).sum()), 3), "K range", [round(float(q), 2) for q in (b["K"].min(), b["K"].max())])
    axs[0].set_ylabel("share of surface"); axs[0].legend(frameon=False)
    guard.fig(2, "input_curvature", fig, "Exact curvature of each surface before and after the embedding in 32 dimensions. The embedding changes curvature mildly, so the networks start from a known shape.", STATE)

    # ---- untrained networks: chance level of the Ricci share ----
    rec = []
    for n in NAMES:
        s = grid(n, 32)
        for step in (None, 1.0, .5, .1):
            for seed in range(3):
                torch.manual_seed(seed); fits, summ, _ = analyse(Net(32, 10, step).double(), s, emb, 49)
                rec += [dict(f, surface=n, step=step or 0, seed=seed, layer=l, K99=summ[l]["K_p99"]) for l, f in enumerate(fits)]
    R = pd.DataFrame(rec); R.to_csv(STATE.parent / "results" / "untrained_pilot.csv", index=False)
    cols = ["r2_ricci", "null95_ricci", "r2_wricci", "null95_wricci", "r2_size", "r2_task", "ceiling"]
    print(R.groupby(["surface", "step"])[cols].median().round(3)); print("share of layers with p<.05", (R.p_ricci < .05).mean(), (R.p_wricci < .05).mean(), "a>0", (R.a > 0).mean())
    fig, axs = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
    for ax, n in zip(axs, NAMES):
        for step, col, lab in ((0, BLUE, "plain"), (.1, ORANGE, "residual, step 0.1")):
            g = R[(R.surface == n) & (R.step == step)].groupby("layer")[["r2_ricci", "ceiling"]].median()
            ax.plot(g.index + 1, g.ceiling, color=col, lw=2, ls="--"); ax.plot(g.index + 1, g.r2_ricci, color=col, lw=2, label=lab)
        ax.set_title(n.replace("_", " ")); ax.set_xlabel("layer"); ax.set_ylim(0, .6)
    axs[0].set_ylabel("share of metric change explained"); axs[0].legend(frameon=False)
    guard.fig(2, "untrained_share", fig, "Untrained networks, median of 3. Solid: share explained by the Ricci term. Dashed: the most any direction-free term could explain on a surface. This is the starting level that trained networks have to exceed.", STATE)

    # ---- graph curvature against exact curvature at the input ----
    rec = []
    for n in NAMES:
        u, v, X, y, part = pts[n]
        K = torch.zeros(len(u))
        for p, (fn, *_r) in enumerate(surfaces.PARTS[n]):
            m = part == p; XJ = fn(*var(u[m], v[m])); K[m] = layer_geometry(emb(XJ), surfaces.logdet_jet(metric_jet(XJ)))["K"]
        H = X @ emb.Q.T + emb.amp * torch.tanh(X @ emb.B.T + emb.c)
        for k in (20, 50, 100):
            A, D = knn(H, k)
            for kind in ("approx_orc", "aug_forman"):
                rec.append(dict(surface=n, k=k, kind=kind, rho=spearman(node_curvature(A, kind).numpy(), K.numpy())))
            eps = float((D * A).max(1).values.median()); nodes = np.random.default_rng(0).choice(len(u), 150, replace=False)
            rec.append(dict(surface=n, k=k, kind="ball_ollivier", rho=spearman(ball_ollivier(D, eps, nodes, np.random.default_rng(1)), K.numpy()[nodes])))
    G = pd.DataFrame(rec); G.to_csv(STATE.parent / "results" / "graph_pilot.csv", index=False)
    print(G.pivot_table(index=["surface", "kind"], columns="k", values="rho").round(2))
    return


if __name__ == "__main__":
    app.run()
