"""Events and scores for one sequence of feature clouds (the same points at layer 0, 1, 2, ...).

Cut edge: a kNN link at layer l whose two ends lie in different connected pieces at layer l+h (h = 1, 2).
Torn link (added after the pilot, before the main runs): the ends are TORN_HOPS or more hops apart at layer l+h,
disconnected included, i.e. their neighbourhoods neither overlap nor touch any more.
Everything here looks at saved features only."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import geometry as g

MIN_EVENTS = 10       # cut links needed before a transition is scored
LOOP_PERSISTENCE = 6  # hops; on the known shapes real loops last 10 or more, sampling noise 5 or less
TORN_HOPS = 4
MAX_DUPLICATES = 0.05
# higher = more likely to be cut
PREDICTORS = {"orc": lambda e: -e["orc"], "forman": lambda e: -e["forman"],
              "length": lambda e: e["length"], "jaccard": lambda e: -e["jaccard"]}


def matched_auc(score, cut, control, bins=10):
    """AUC of score inside equal-count bins of control: does it add anything beyond control?"""
    b = np.searchsorted(np.quantile(control, np.linspace(0, 1, bins + 1)[1:-1]), control, side="right")
    num = den = 0.0
    for q in np.unique(b):
        m = b == q
        p = cut[m].sum(); w = p * (m.sum() - p)
        if w:
            num += w * roc_auc_score(cut[m], score[m]); den += w
    return num / den if den else np.nan


def noise_step(X, A, k, kept, seed=0, steps=9):
    """The same cloud plus isotropic noise, sized so that as many links survive as in the real next layer.
    This is what a step with no learned motion looks like (idea from the Idea 1 study's jitter_null)."""
    X = np.asarray(X, dtype=np.float64)
    noise = np.random.default_rng(seed).normal(size=X.shape) * X.std()
    lo, hi = -10.0, 5.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        B = g.knn_adjacency(g.distances(X + 2.0 ** mid * noise), k)
        lo, hi = (mid, hi) if float((A * B).sum() / A.sum()) > kept else (lo, mid)
    return B


def score_links(e, cut, cross, lost):
    out = {"links": len(cut), "cut": int(cut.sum()), "cut_cross_share": float(cross[cut].mean()) if cut.any() else np.nan,
           **{f"auc_{n}{t}": np.nan for n in PREDICTORS for t in ("", "_cross", "_lost")}}
    if cut.sum() < MIN_EVENTS or (~cut).sum() < MIN_EVENTS:
        return out
    s = {n: f(e) for n, f in PREDICTORS.items()}
    m = int(cut.sum())
    for n, v in s.items():
        out[f"auc_{n}"] = roc_auc_score(cut, v)
        out[f"ap_{n}"] = average_precision_score(cut, v)
        top = np.argsort(-(v + 1e-9 * np.random.default_rng(0).random(len(v))))[:m]
        out[f"prec_{n}"] = float(cut[top].mean())  # = recall when as many links are flagged as were cut
    for c in ("orc", "forman"):
        out[f"auc_{c}_given_length"] = matched_auc(s[c], cut, s["length"])
        out[f"auc_{c}_given_jaccard"] = matched_auc(s[c], cut, s["jaccard"])
    out["auc_length_given_orc"] = matched_auc(s["length"], cut, s["orc"])
    if MIN_EVENTS <= (cut & cross).sum() <= cross.sum() - MIN_EVENTS:  # among links joining the two classes only
        for n in s:
            out[f"auc_{n}_cross"] = roc_auc_score(cut[cross], s[n][cross])
    # any shake breaks weak links; a real cut must stand out among the links that were lost anyway
    if (lost & ~cut).sum() >= MIN_EVENTS and (lost & cut).sum() >= MIN_EVENTS:
        for n in s:
            out[f"auc_{n}_lost"] = roc_auc_score(cut[lost], s[n][lost])
    return out


def measure(feats, y, k, with_loops=True, horizons=(1, 2)):
    """feats: list of (n, d) arrays. Returns (per-layer rows, per-transition rows)."""
    y = np.asarray(y)
    G = []
    layers = []
    for l, X in enumerate(feats):
        D = g.distances(X); A = g.knn_adjacency(D, k)
        e = g.edge_measures(D, A); comp = g.components(A)
        G.append((e, comp, A, g.hops(A)))
        cross = y[e["i"]] != y[e["j"]]
        row = {"layer": l, "duplicates": g.duplicate_share(X), "pieces": int(comp.max() + 1), "cross_links": int(cross.sum())}
        for c in ("orc", "forman"):
            row.update({f"{c}_min": float(e[c].min()), f"{c}_p1": float(np.quantile(e[c], .01)), f"{c}_mean": float(e[c].mean())})
        for c in (0, 1):
            kc = max(10, k // 2); Xc = np.asarray(X)[y == c]
            row[f"pieces_class{c}"] = int(g.components(g.knn_adjacency(g.distances(Xc), kc)).max() + 1)
            if with_loops:
                L = g.loops(Xc, kc)
                row[f"loops_class{c}"] = int((np.minimum(L[:, 1], 1e9) - L[:, 0] >= LOOP_PERSISTENCE).sum())
        layers.append(row)
    trans = []
    for h in horizons:
        for l in range(len(feats) - h):
            e, comp = G[l][0], G[l + h][1]
            cut = comp[e["i"]] != comp[e["j"]]
            ok = max(layers[q]["duplicates"] for q in range(l, l + h + 1)) <= MAX_DUPLICATES
            B = G[l + h][2].numpy()
            lost = B[e["i"], e["j"]] == 0
            row = {"layer": l, "horizon": h, "usable": ok, "lost_share": float(lost.mean()),
                   **score_links(e, cut, y[e["i"]] != y[e["j"]], lost)}
            cross = y[e["i"]] != y[e["j"]]
            torn = G[l + h][3][e["i"], e["j"]] >= TORN_HOPS
            row.update({f"torn_{n}": v for n, v in score_links(e, torn, cross, lost).items()})
            if h == 1 and 0 < lost.sum() < len(lost):
                N = noise_step(feats[l], G[l][2], k, 1 - lost.mean(), seed=l)
                nc, nl = g.components(N), N.numpy()[e["i"], e["j"]] == 0
                row["noise_cut"] = int((nc[e["i"]] != nc[e["j"]]).sum())
                nt = g.hops(N)[e["i"], e["j"]] >= TORN_HOPS
                row.update({f"noisetorn_{n}": v for n, v in score_links(e, nt, cross, nl).items()})
                for n in ("orc", "length"):
                    v = PREDICTORS[n](e)
                    row[f"lostauc_{n}"] = roc_auc_score(lost, v)
                    if 0 < nl.sum() < len(nl): row[f"noise_lostauc_{n}"] = roc_auc_score(nl, v)
            trans.append(row)
    return layers, trans
