"""
Can a fresh network learn a task by copying the Ricci flow of a trained network?

A teacher is trained with plain BCE. A student with a different random init is trained only to match
the teacher's layerwise flow; it never sees labels or teacher outputs. Graphs come from the teacher's
kNN graphs G_l on the same batch.

  curv   match kappa_l(e), the approx. Ollivier curvature of every teacher edge at every hidden layer
         (student curvature from a soft, differentiable kNN graph)
  edge   match delta_l(e) = log d_{l+1}(e) - log d_l(e), the stretching of every edge of G_l
         (distances divided by their mean over G_l)
  both   curv + edge
  edge0  like edge, but every layer uses the edges of the shared input graph G_0, so the choice of
         edges reveals nothing about the teacher
  shuf   control: edge with the delta values permuted over the edges of each G_l, so only the
         teacher's graphs are left, not its flow
  curvshuf  the same control for curv: kappa values permuted over the edges of each G_l
  dist   reference: match all pairwise distances of the last hidden layer (relational distillation)

Teachers: 'ce' (trained), 'rand' (same init, untrained; control).
Losses are divided by the variance of the target, so 1.0 = no better than a constant, 0 = perfect.
"""
import argparse, copy, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load, ROOT
from ricci_training import FlowMLP, knn_adjacency, edge_curvature

EPS = 1e-2


def soft_adjacency(h, k, tau):
    """Differentiable kNN graph: node i links to j with sigmoid((1 - d_ij / r_i) / tau), r_i halfway
    between its k-th and (k+1)-th neighbour distance; symmetrised with max. tau -> 0 gives the kNN graph."""
    sq = (h ** 2).sum(1)
    d = (sq[:, None] + sq[None] - 2 * h @ h.T).clamp(min=0)
    d = (d + 1e-12 * d.detach().mean() + 1e-30).sqrt()
    eye = torch.eye(len(h), dtype=torch.bool)
    r = d.masked_fill(eye, float("inf")).topk(k + 1, dim=1, largest=False).values[:, -2:].mean(1)
    A = torch.sigmoid((1 - d / (r[:, None] + 1e-30)) / tau).masked_fill(eye, 0.0)
    return torch.maximum(A, A.T)


def curvature(A):
    """Approx. Ollivier curvature (same formula as ricci_training.edge_curvature), with gradients."""
    deg = A.sum(1).clamp(min=1)
    di, dj = deg[:, None], deg[None]
    T = A @ A
    mx, mn = torch.maximum(di, dj), torch.minimum(di, dj)
    base = 1 - 1 / di - 1 / dj
    return (0.5 * T / mx - 0.5 * (F.relu(base - T / mn) + F.relu(base - T / mx) - T / mx)) * A


def edge_len(h, i, j):
    d = (h[i] - h[j]).pow(2).sum(1)
    d = (d + 1e-12 * d.detach().mean() + 1e-30).sqrt()
    return torch.log(d / d.mean() + EPS)


@torch.no_grad()
def targets(feats, k):
    out = []
    for l, h in enumerate(feats):
        A = knn_adjacency(h, k)
        i, j = torch.triu(A, 1).nonzero(as_tuple=True)
        t = {"i": i, "j": j, "kappa": edge_curvature(A, "approx_orc")[i, j]}
        if l + 1 < len(feats):
            t["delta"] = edge_len(feats[l + 1], i, j) - edge_len(h, i, j)
        out.append(t)
    return out


def fvu(x, t):
    return ((x - t) ** 2).mean() / (t.var() + 1e-8)


def match_loss(arm, fs, ft, tg, a):
    if arm == "dist":
        iu = torch.triu_indices(len(fs[-1]), len(fs[-1]), 1)
        x, t = (edge_len(f[-1], *iu) for f in (fs, ft))
        return fvu(x, t)
    terms = []
    if arm == "curvshuf":
        for t in tg[1:]:
            t["kappa"] = t["kappa"][torch.randperm(len(t["kappa"]))]
    if arm in ("curv", "both", "curvshuf"):  # layer 0 is the shared input, nothing to match
        for h, t in zip(fs[1:], tg[1:]):
            terms.append(fvu(curvature(soft_adjacency(h, a.k, a.tau))[t["i"], t["j"]], t["kappa"]))
    if arm == "edge0":
        i, j = tg[0]["i"], tg[0]["j"]
        for l in range(len(fs) - 1):
            terms.append(fvu(edge_len(fs[l + 1], i, j) - edge_len(fs[l], i, j), edge_len(ft[l + 1], i, j) - edge_len(ft[l], i, j)))
    if arm == "shuf":
        for t in tg[:-1]:
            t["delta"] = t["delta"][torch.randperm(len(t["delta"]))]
    if arm in ("edge", "both", "shuf"):
        for l, t in enumerate(tg[:-1]):
            terms.append(fvu(edge_len(fs[l + 1], t["i"], t["j"]) - edge_len(fs[l], t["i"], t["j"]), t["delta"]))
    return torch.stack(terms).mean()


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))


@torch.no_grad()
def evaluate(m, teacher, Xtr, ytr, Xte, yte, k):
    """Accuracy of the last hidden layer on test data, and how well the teacher flow is reproduced there."""
    A, B = (m.hidden_features(X)[-1].numpy() for X in (Xtr, Xte))
    sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
    y, yt = ytr.numpy(), yte.numpy()
    pred_t = (teacher(Xte) > 0).float().numpy()
    probe = LogisticRegression(max_iter=3000).fit(A, y)
    out = {"probe": probe.score(B, yt) * 100, "agree_teacher": float((probe.predict(B) == pred_t).mean() * 100),
           "knn": KNeighborsClassifier(10).fit(A, y).score(B, yt) * 100}
    # few-label probe: 5 labelled points per class, averaged over 20 draws
    g, few = np.random.RandomState(0), []
    for _ in range(20):
        s = np.concatenate([g.choice(np.where(y == c)[0], 5, replace=False) for c in (0, 1)])
        few.append(LogisticRegression(max_iter=3000).fit(A[s], y[s]).score(B, yt) * 100)
    out["probe_10labels"] = float(np.mean(few))
    # no labels at all: two clusters, best naming
    c = KMeans(2, n_init=10, random_state=0).fit(A).predict(B); acc = (c == yt).mean() * 100
    out["cluster"] = float(max(acc, 100 - acc))
    fs, ft = m.hidden_features(Xte), teacher.hidden_features(Xte); tg = targets(ft, k)
    out["flow_corr_curv"] = [corr(edge_curvature(knn_adjacency(h, k), "approx_orc")[t["i"], t["j"]], t["kappa"])
                             for h, t in zip(fs[1:], tg[1:])]
    out["flow_corr_edge"] = [corr(edge_len(fs[l + 1], t["i"], t["j"]) - edge_len(fs[l], t["i"], t["j"]), t["delta"])
                             for l, t in enumerate(tg[:-1])]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="circles"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", nargs="+", default=["curv:ce", "edge:ce", "both:ce", "dist:ce", "curv:rand", "edge:rand", "both:rand"])
    p.add_argument("--steps", type=int, default=2000); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--k", type=int, default=25); p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=512); p.add_argument("--n", type=int, default=1000)
    p.add_argument("--depth", type=int, default=8); p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "flow_match"))
    a = p.parse_args(); torch.set_num_threads(a.threads)
    Xtr, ytr, Xte, yte = load(a.dataset, a.seed)
    if len(Xtr) > a.n:
        g = torch.Generator().manual_seed(10_000 + a.seed)
        s = torch.cat([(i := (ytr == c).nonzero(as_tuple=True)[0])[torch.randperm(len(i), generator=g)[:a.n // 2]] for c in (0, 1)])
        Xtr, ytr = Xtr[s], ytr[s]
    d = os.path.join(a.out, a.dataset); os.makedirs(d, exist_ok=True)

    torch.manual_seed(a.seed); rand = FlowMLP(Xtr.shape[1], 25, a.depth); teacher = copy.deepcopy(rand)
    opt = torch.optim.Adam(teacher.parameters(), lr=1e-3)
    for _ in range(a.steps):
        opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(teacher(Xtr), ytr).backward(); opt.step()
    T = {"ce": teacher, "rand": rand}
    torch.manual_seed(5000 + a.seed); init = FlowMLP(Xtr.shape[1], 25, a.depth)  # fresh, unrelated init
    base = os.path.join(d, f"baseline_seed{a.seed}.json")
    if not os.path.exists(base):
        with torch.no_grad():
            head = float(((teacher(Xte) > 0).float() == yte).float().mean() * 100)
        json.dump({"teacher_head": head, "teacher": evaluate(teacher, teacher, Xtr, ytr, Xte, yte, a.k),
                   "student_init": evaluate(init, teacher, Xtr, ytr, Xte, yte, a.k)}, open(base, "w"))
    for spec in a.arms:
        path = os.path.join(d, f"{spec.replace(':', '_')}_seed{a.seed}.json")
        if os.path.exists(path):
            continue
        arm, t = spec.split(":"); t = T[t]; m = copy.deepcopy(init); t0 = time.time()
        torch.manual_seed(7000 + a.seed); opt = torch.optim.Adam(m.parameters(), lr=a.lr); hist = []
        for step in range(a.steps):
            xb = Xtr[torch.randperm(len(Xtr))[:a.batch]]
            with torch.no_grad():
                ft = t.hidden_features(xb)
            loss = match_loss(arm, m.hidden_features(xb), ft, None if arm == "dist" else targets(ft, a.k), a)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.hidden.parameters(), 1.0); opt.step()
            if step % 100 == 0 or step == a.steps - 1:
                hist.append([step, float(loss)])
        res = evaluate(m, t, Xtr, ytr, Xte, yte, a.k)
        res.update(loss=hist, seconds=time.time() - t0, args=vars(a))
        json.dump(res, open(path, "w"))
        print(f"{a.dataset} s{a.seed} {spec}: loss {hist[0][1]:.2f}->{hist[-1][1]:.2f} probe {res['probe']:.1f} 10lab {res['probe_10labels']:.1f} "
              f"cluster {res['cluster']:.1f} curvcorr {np.round(res['flow_corr_curv'], 2).tolist()} edgecorr {np.round(res['flow_corr_edge'], 2).tolist()} {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
