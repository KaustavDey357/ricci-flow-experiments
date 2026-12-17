"""All measurements on one finished (or untrained) network: flow, shape of the features, and what it learned."""
import numpy as np
import torch
import torch.nn.functional as F
import flow_metrics as fm
import data


@torch.no_grad()
def clouds(net, X, pool, dev):
    """Feature clouds of every layer. Full activations are collected one layer at a time and reduced at once,
    so neither the GPU nor the shared WSL memory ever holds more than one wide layer."""
    def run(keep):
        out = []
        for b in X.split(250):
            with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
                out.append([c.float() for i, c in enumerate(net.clouds(data.normalise(b.to(dev)), pool)) if i in keep])
        return [isometric(torch.cat(q), dev).cpu() for q in zip(*out)]
    n = len(net.LAYERS)
    return run(range(n)) if pool == "gap" else [run([i])[0] for i in range(n)]


@torch.no_grad()
def isometric(h, dev):
    """Wide clouds (full activations, 65,536 numbers per image) rewritten in at most n coordinates with exactly the same
    distances. Noise, smoothing and every measure only mix points, so nothing changes except memory."""
    if h.shape[1] <= len(h): return h
    h = h - h.mean(0, keepdim=True); G = torch.zeros(len(h), len(h), dtype=torch.float64, device=dev)
    for p in h.split(8192, 1):
        p = p.to(dev).double(); G += p @ p.T
    w, U = torch.linalg.eigh(G); keep = w > w[-1] * 1e-12
    return (U[:, keep] * w[keep].sqrt()).float()


@torch.no_grad()
def shape_stats(h, y, curv):
    """Neural collapse (NC1 = within / between spread), effective dimension, evenness on the sphere, curvature by class."""
    h = h.double(); c = h - h.mean(0); M = torch.stack([c[y == k].mean(0) for k in range(10)])
    W = c - M[y]
    ev = torch.linalg.svdvals(c) ** 2
    Sb = M.T @ M / 10
    nc1_full = float((W * (W @ torch.linalg.pinv(Sb, rtol=1e-6))).sum() / len(h) / 10) if h.shape[1] <= 512 else float("nan")
    z = F.normalize(h, dim=1); D = torch.pdist(z.float()) ** 2
    cls = [curv[y == k] for k in range(10)]
    return dict(nc1=nc1_full, within_over_between=float((W ** 2).sum() / len(h) / (M ** 2).sum(1).mean()),
                class_tightness=[float((W[y == k] ** 2).sum(1).mean() / (c ** 2).sum(1).mean()) for k in range(10)],
                eff_dim=float(ev.sum() ** 2 / (ev ** 2).sum()), top1_var=float(ev[0] / ev.sum()),
                uniformity=float(torch.log(torch.exp(-2 * D).mean())),
                curv_class_mean=[float(v.mean()) for v in cls], curv_class_sd=[float(v.std()) for v in cls])


@torch.no_grad()
def sphere_reference(n, dim, k, dev, seed=0):
    """Spread of curvature for points spread evenly on a sphere of the same effective dimension (the 'ideal' ending)."""
    g = torch.Generator(device=dev).manual_seed(seed); d = max(2, round(dim) + 1)
    return float(fm.node_curvature(fm.knn_graph(F.normalize(torch.randn(n, d, generator=g, device=dev), dim=1), k)).std())


def flow(net, X, y, dev, ks=(20, 50, 100), main_k=50):
    """Returns a list of rows, one per pooling x neighbour count x layer step, plus one row per layer of shape measures."""
    steps, layers = [], []
    yd = y.to(dev)
    for pool in ("gap", "flat"):
        C = clouds(net, X, pool, dev)
        for k in (ks if pool == "gap" else (main_k,)):
            for i in range(len(C)):
                a = C[i].to(dev); A = fm.knn_graph(a, k); curv = fm.node_curvature(A)
                row = dict(pool=pool, k=k, layer=i, curv_mean=float(curv.mean()), curv_sd=float(curv.std()),
                           same_class=float((A * (yd[:, None] == yd[None])).sum() / A.sum()))
                if k == main_k and pool == "gap":
                    row |= shape_stats(a, yd, curv); row["sphere_sd"] = sphere_reference(len(a), row["eff_dim"], k, dev)
                layers.append(row)
                if i < len(C) - 1:
                    r = dict(pool=pool, k=k, step=i, **fm.step_test(a, C[i + 1].to(dev), k))
                    if k == main_k and pool == "gap":      # shuffled layer order: jump to every layer that is not next
                        v = [fm.link_coefs(a, C[j].to(dev), A)["unique"] for j in range(1, len(C)) if j not in (i, i + 1)]
                        r["unique_shuffled"] = float(np.nanmean(v))
                    steps.append(r)
                del a, A
    return steps, layers


def linear_probe(net, Xtr, ytr, Xva, yva, dev):
    """Validation accuracy of a linear classifier on the frozen last-layer features (trained on training images only)."""
    def feats(X):
        with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
            return torch.cat([net(data.normalise(b.to(dev))).float() for b in X.split(500)])
    a, b = feats(Xtr), feats(Xva); m, s = a.mean(0), a.std(0) + 1e-5
    a, b = (a - m) / s, (b - m) / s
    W = torch.zeros(10, a.shape[1], device=dev, requires_grad=True); c = torch.zeros(10, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, c], max_iter=150, line_search_fn="strong_wolfe")
    def step():
        opt.zero_grad(); l = F.cross_entropy(a @ W.T + c, ytr.to(dev)) + 1e-4 * (W ** 2).sum(); l.backward(); return l
    opt.step(step)
    return float(((b @ W.T + c).argmax(1) == yva.to(dev)).float().mean())
