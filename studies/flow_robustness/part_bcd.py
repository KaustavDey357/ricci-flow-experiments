"""Measurements on the Part B networks (validation images only). Every output file is written once, so reruns resume.
  flow   : flow profile at the 10 saved points of training (CPU)          -> results/b/flow_<run>_e<epoch>.json
  attack : smallest PGD-20 attack that fools the network, 1,000 images (GPU) -> results/c/attack_<run>.npz
  local  : per-image flow with two separate sets of other images (CPU)    -> results/c/local_<run>.npz
  smooth : input-to-feature Jacobian size and its change over 1/255 (CPU) -> results/d/<run>.json
Usage: part_bcd.py STAGE [--watch]"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from data import probe, split
from gram_flow import dist2, edge_curvature, gram, graph, matched, neighbour_overlap, smoothed, step
from preact_resnet import PreActResNet18
torch.set_num_threads(2)
RUNS = Path(__file__).resolve().parents[1] / "runs" / "flow_robustness"; RES = Path(__file__).parent / "results"
EPOCHS = (0, 1, 2, 3, 5, 8, 12, 18, 24, 30); GRID = (1, 2, 3, 4, 6, 8, 10, 12, 16)
PUBLIC = ("Standard", "Carmon2019Unlabeled", "Wang2023Better_WRN-28-10", "Zhang2019Theoretically")


def net_at(run, e, train=None):
    net = PreActResNet18(); net.load_state_dict(torch.load(RUNS / run / f"e{e:02d}.pt", weights_only=True))
    if e == 0:      # no batch statistics exist before training: take them from 1,000 training images
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None
        net.train()
        with torch.no_grad():
            for b in train[0][:1000].float().div(255).split(250): net(b)
    return net.eval()


@torch.no_grad()
def feature_grams(net, x):
    parts = [[f.flatten(1) for f in net(b, feats=True)[1]] for b in x.split(250)]
    logits = torch.cat([net(b) for b in x.split(250)])
    return [gram(torch.cat(p)) for p in zip(*parts)], logits


def flow(run, e, tr, va):
    out = RES / "b" / f"flow_{run}_e{e:02d}.json"
    if out.exists() or not (RUNS / run / f"e{e:02d}.pt").exists(): return False
    net, rows = net_at(run, e, tr), []
    for r in (0, 1):
        x, y = probe(va, r); G, _ = feature_grams(net, x)
        for l in range(len(G) - 1):
            rows.append(dict(draw=r, k=50, kind="approx_orc", layer=l + 1, **step(G[l], G[l + 1], 50, y=y)))
            if e == 30:
                rows.append(dict(draw=r, k=20, kind="approx_orc", layer=l + 1, **step(G[l], G[l + 1], 20, y=y)))
                rows.append(dict(draw=r, k=50, kind="aug_forman", layer=l + 1, **step(G[l], G[l + 1], 50, kind="aug_forman", null=False)))
    json.dump(dict(run=run, epoch=e, rows=rows), open(out, "w"))
    print(out.name, round(np.mean([r["unique_excess"] for r in rows if r["k"] == 50 and r["kind"] == "approx_orc"]), 4), flush=True); return True


def local_step(Ga, Gb, k, seed):
    """Each image's share of the semi-partial coefficient (mean over its links), minus the same for matched noise."""
    A = graph(Ga, k); K = edge_curvature(A); i, j = torch.where(torch.triu(A) > 0); n = len(A)
    ll = lambda G: 0.5 * torch.log(dist2(G)[i, j] + 1e-24); la = ll(Ga)
    M = torch.stack([torch.ones_like(la), la, la ** 2] + [ll(smoothed(Ga, A, e)) - la for e in (.05, .3)], 1)
    res = lambda v: v - M @ torch.linalg.lstsq(M, v[:, None]).solution[:, 0]
    rk = res(K[i, j].double())
    def share(G):
        dl = ll(G) - la; c = rk * res(dl) / (rk.norm() * (dl - dl.mean()).norm()) * len(i)
        s = torch.zeros(n, dtype=torch.float64).index_add_(0, i, c).index_add_(0, j, c)
        return s / A.sum(1)
    return share(Gb) - share(matched(Ga, A, neighbour_overlap(A, graph(Gb, k)), k, seed))


def targets(va):
    """1,000 target images and two separate sets of 500 others, all class-balanced."""
    (x0, y0), (x1, y1) = probe(va, 0), probe(va, 1)
    half = torch.zeros(len(y1), dtype=torch.bool)
    for c in range(10): half[torch.where(y1 == c)[0][:50]] = True
    return x0, y0, (x1[half], x1[~half])


def summarise_local(Gs, logits, y):
    """Gs: Gram matrices of targets + both context sets (2,000 images)."""
    n, loc = len(y), []
    for c in (0, 1):
        ix = torch.cat([torch.arange(n), torch.arange(500) + n + 500 * c]); H = torch.eye(len(ix), dtype=torch.float64) - 1 / len(ix)
        sub = [H @ G[ix][:, ix] @ H for G in Gs]
        loc.append(torch.stack([local_step(a, b, 50, 7) for a, b in zip(sub, sub[1:])]).mean(0)[:n].numpy())
    A = graph(Gs[-1][:n, :n], 50); pur = ((A * (y[:, None] == y[None])).sum(1) / A.sum(1)).numpy()
    z = logits[:n]; own = z.gather(1, y[:, None])[:, 0]; margin = own - z.masked_fill(F.one_hot(y, 10).bool(), -1e9).max(1).values
    return dict(local=np.stack(loc), purity=pur, margin=margin.numpy(), y=y.numpy())


def local(run, va):
    out = RES / "c" / f"local_{run}.npz"
    if out.exists(): return False
    if run in PUBLIC:
        from measure_zoo import images
        from zoo import Zoo
        d = list(images()); x0, y0, x1, y1 = d[0][2], d[0][3], d[1][2], d[1][3]
        half = torch.zeros(len(y1), dtype=torch.bool)
        for c in range(10): half[torch.where(y1 == c)[0][:50]] = True
        net = Zoo(run); h = torch.cat([x0, x1[half], x1[~half]]); Gs = [gram(h)]
        with torch.no_grad():
            for f in net.stages():
                h = torch.cat([f(b) for b in h.split(50)]); Gs.append(gram(h))
            logits = net.fc(h)
    else:
        x0, y0, ctx = targets(va); Gs, logits = feature_grams(net_at(run, 30), torch.cat([x0, *ctx]))
    r = summarise_local(Gs, logits, y0); np.savez(out, **r)
    print(out.name, "agreement between context sets", round(float(np.corrcoef(r["local"])[0, 1]), 3), flush=True); return True


def attack(run, va):
    from train_b import pgd
    out = RES / "c" / f"attack_{run}.npz"
    if out.exists(): return False
    if run in PUBLIC:
        from measure_zoo import images
        from zoo import Zoo
        _, _, x, y = next(images()); net = Zoo(run).cuda()
    else:
        x, y = probe(va, 0); net = net_at(run, 30).cuda()
    for p in net.parameters(): p.requires_grad_(False)
    torch.manual_seed(0); first = torch.full((len(y),), 99)
    for a in (0, *GRID):
        for b in torch.arange(len(y)).split(100):
            xb, yb = x[b].cuda(), y[b].cuda(); z = pgd(net, xb, yb, a / 255, 20, max(a / 255 / 4, 1 / 1020)) if a else xb
            with torch.no_grad(): bad = (net(z).argmax(1) != yb).cpu()
            first[b] = torch.where(bad & (first[b] == 99), torch.tensor(a), first[b])
    np.savez(out, smallest=first.numpy()); print(out.name, "robust at 8/255", float((first > 8).float().mean()), flush=True); return True


def smooth(run, va):
    out = RES / "d" / f"{run}.json"
    if out.exists(): return False
    net = net_at(run, 30); x, y = probe(va, 0); x = x[::5]; g = torch.Generator().manual_seed(0)
    feat = lambda z: net(z, feats=True)[1][-1]
    with torch.no_grad(): f = feat(x); scale = (f - f.mean(0)).norm(dim=1).mean()
    d = (torch.randint(0, 2, x.shape, generator=g) * 2 - 1) / 255; size, change = [], []
    for _ in range(8):
        v = torch.randn(f.shape, generator=g); J = []
        for z in (x, x + d):
            z = z.clone().requires_grad_(); J.append(torch.autograd.grad((feat(z) * v).sum(), z)[0].flatten(1))
        size.append((J[0] ** 2).sum(1)); change.append((J[1] - J[0]).norm(dim=1) / J[0].norm(dim=1).clamp(min=1e-12))
    r = dict(run=run, jac=float((torch.stack(size).mean(0).sqrt() / scale).mean()), change=float(torch.stack(change).mean()),
             jac_each=(torch.stack(size).mean(0).sqrt() / scale).tolist(), change_each=torch.stack(change).mean(0).tolist())
    json.dump(r, open(out, "w")); print(run, "Jacobian", round(r["jac"], 3), "change", round(r["change"], 3), flush=True); return True


if __name__ == "__main__":
    for s in "bcd": (RES / s).mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]; tr, va = split(); names = [f"{a}_s{s}" for s in range(3) for a in ("standard", "adv8", "noise", "adv4")]
    while True:
        done = [r for r in names if (RUNS / r / "done.json").exists()]
        try:
            for r in done + (list(PUBLIC) if stage in ("attack", "local") else []):
                if stage == "flow": [flow(r, e, tr, va) for e in EPOCHS[::-1]]
                else: dict(attack=attack, local=local, smooth=smooth)[stage](r, va)
        except Exception as e:
            print("FAILED", stage, r, type(e).__name__, str(e)[:300], flush=True); raise
        if "--watch" not in sys.argv or len(done) == len(names): break
        time.sleep(120)
    print(stage.upper(), "FINISHED" if len(done) == len(names) else f"{len(done)} networks so far", flush=True)
