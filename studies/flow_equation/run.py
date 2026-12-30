"""Train one network and measure it. Skips finished runs. Usage: run.py surface arm seed"""
import json, os, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
from data import load
from surfaces import grid, Embedding, PARTS, logdet_jet, metric_jet
from jets import var
from geometry import layer_geometry, to_frame
from nets import Net
from flowfit import analyse
import graphcurv
from graphcurv import hop_distances

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
ARMS = {"plain": dict(), "res1": dict(step=1.), "res05": dict(step=.5), "res01": dict(step=.1),
        "res1_d5": dict(step=1., depth=5), "res01_d50": dict(step=.1, depth=50),
        "plain_softplus": dict(act="softplus"), "res01_softplus": dict(step=.1, act="softplus"),
        "plain_relu": dict(act="relu"), "res01_relu": dict(step=.1, act="relu"),
        "plain_randlab": dict(), "res01_randlab": dict(step=.1)}
MAIN = ("plain", "res1", "res05", "res01")


def accuracy(net, d):
    with torch.no_grad():
        return float(((net(d["h"]) > 0).double() == d["y"]).double().mean())


def bridge(net, name, pts):
    """Graph curvature and the paper's layer coefficient against their exact counterparts at the same points."""
    K, tr = [], []
    n = len(pts["u"])
    order, Ks, trs = [], [], []
    for p, (fn, *_) in enumerate(PARTS[name]):
        m = (pts["part"] == p).nonzero()[:, 0]; X = fn(*var(pts["u"][m], pts["v"][m])); base = logdet_jet(metric_jet(X))
        feats, _ = net.jets(Embedding()(X)); G = [layer_geometry(F, base) for F in feats]
        order.append(m); Ks.append(torch.stack([g["K"] for g in G]))
        trs.append(torch.stack([to_frame(a["Li"], b["g"] - a["g"]).diagonal(dim1=-2, dim2=-1).mean(-1) for a, b in zip(G, G[1:])]))
    idx = torch.argsort(torch.cat(order)); K = torch.cat(Ks, 1)[:, idx]; tr = torch.cat(trs, 1)[:, idx]
    with torch.no_grad():
        h, H = pts["h"], [pts["h"]]
        for l in net.layers:
            a = torch.nn.functional.gelu(l(h)); h = a if net.step is None else h + net.step * a; H.append(h)
    out = []
    for k in (20, 50, 100):
        As = [graphcurv.knn(h, k)[0] for h in H]
        for kind in ("approx_orc", "aug_forman"):
            C = [graphcurv.node_curvature(A, kind) for A in As]
            for l, c in enumerate(C):
                r = dict(k=k, kind=kind, layer=l, rho_K=graphcurv.spearman(c.numpy(), K[l].numpy()))
                if k == 50 and l < len(tr):
                    if kind == "approx_orc":
                        D = hop_distances(As[l + 1], need=As[l] > 0)
                        eta = torch.where(As[l] > 0, D, torch.zeros(())).sum(1) / As[l].sum(1) - 1
                        etas = [eta] if l == 0 else etas + [eta]
                    e = etas[l]
                    r |= dict(paper_coef=pear(c, e), exact_coef=pear(K[l], tr[l]), exact_rank=graphcurv.spearman(K[l].numpy(), tr[l].numpy()),
                              rho_eta=graphcurv.spearman(e.numpy(), tr[l].numpy()))
                out.append(r)
    return out


def pear(a, b):
    ok = a.isfinite() & b.isfinite()
    return float(torch.corrcoef(torch.stack([a[ok], b[ok]]))[0, 1])


def run(name, arm, seed, steps=3000, out="results/runs"):
    path = HERE / out / f"{name}__{arm}__{seed}.json"
    if path.exists():
        return
    t0 = time.time(); torch.manual_seed(seed)
    net = Net(32, **ARMS[arm]); s, emb = grid(name), Embedding()
    rec = {"surface": name, "arm": arm, "seed": seed, "untrained": dict(zip(("fits", "summ", "acc"), analyse(net, s, emb, 49)))}
    d = load(name, ("train", "val")); X, y = d["train"]["h"].float(), d["train"]["y"].float()
    if "randlab" in arm:
        y = torch.randint(0, 2, y.shape, generator=torch.Generator().manual_seed(seed)).float()
    net.float(); opt = torch.optim.Adam(net.parameters(), 1e-3); hist = []
    for i in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if i % 100 == 99:
            hist.append(loss.item())
    net.double()
    rec |= {"loss": hist, "train_acc": accuracy(net, {"h": d["train"]["h"], "y": y.double()}), "val_acc": accuracy(net, d["val"])}
    rec["trained"] = dict(zip(("fits", "summ", "acc"), analyse(net, s, emb, 99)))
    if arm in MAIN:
        rec["bridge"] = bridge(net, name, d["train"])
    rec["seconds"] = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path.with_suffix(".pt"))
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(path)
    f = [x for x in rec["trained"]["fits"] if x]
    med = lambda k: sorted(x[k] for x in f)[len(f) // 2]
    print(f"{path.stem} train {rec['train_acc']:.3f} val {rec['val_acc']:.3f} ricci {med('r2_ricci'):.3f} a {med('a'):+.4f} weighted {med('r2_wricci'):.3f} a_w {med('a_w'):+.4f} ceiling {med('ceiling'):.2f} task {med('r2_task'):.2f} {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), *([int(sys.argv[4]), sys.argv[5]] if len(sys.argv) > 4 else []))
