"""One run: CIFAR ResNet-18 with cross-entropy plus an optional flow-matching term.
Saves results/<stage>/<setting>/<arm>/seed<seed>.json (and .pt); skips a run that already exists."""
import argparse, json, os, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from data import load_cifar, split, noisy
from flow_reg import flow_loss
from model import ResNet18

SETTINGS = {"noise40": dict(noise=0.4, fraction=1.0, steps=7040), "small10": dict(noise=0.0, fraction=0.1, steps=3000)}
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def augment(x, g):
    """Random crop (4-pixel reflected border) and horizontal flip on the device."""
    n, dev = len(x), x.device
    p = F.pad(x, (4, 4, 4, 4), mode="reflect")
    r, c = torch.randint(0, 9, (2, n), generator=g, device=dev)
    i = torch.arange(32, device=dev)
    cols = c[:, None] + torch.where(torch.rand(n, 1, generator=g, device=dev) < 0.5, 31 - i, i)
    return p[torch.arange(n, device=dev)[:, None, None], :, (r[:, None] + i)[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)


@torch.no_grad()
def logits(model, X, norm, amp):
    model.eval()
    out = []
    for x in X.split(500):
        with amp():
            out.append(model(norm(x)).float())
    model.train()
    return torch.cat(out)


def ece(z, y, bins=15):
    conf, pred = z.softmax(1).max(1)
    b = (conf * bins).long().clamp(max=bins - 1)
    return sum(abs(((pred == y).float() - conf)[b == i].sum().item()) for i in range(bins)) / len(y) * 100


def pgd(model, X, y, norm, amp, eps, steps=20, seed=0):
    """Accuracy under an L-infinity PGD attack; eps in pixel units of 1/255."""
    model.eval()
    for q in model.parameters(): q.requires_grad_(False)
    g, right = torch.Generator(X.device).manual_seed(seed), 0
    for x, t in zip(X.split(250), y.split(250)):
        e = eps / 255
        a = (x + (torch.rand(x.shape, generator=g, device=x.device) * 2 - 1) * e).clamp(0, 1)
        for _ in range(steps):
            a.requires_grad_()
            with amp():
                o = model(norm(a))
            d, = torch.autograd.grad(F.cross_entropy(o.float(), t, reduction="sum"), a)
            a = (x + (a.detach() + 2.5 * e / steps * d.sign() - x).clamp(-e, e)).clamp(0, 1)
        with torch.no_grad(), amp():
            right += (model(norm(a)).argmax(1) == t).sum().item()
    for q in model.parameters(): q.requires_grad_(True)
    model.train()
    return right / len(y) * 100


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--setting", choices=SETTINGS, required=True)
    p.add_argument("--kind", choices=["ce", "ricci", "anti", "random", "keep", "shared", "smooth", "mixup", "decay", "mixup_ricci"], required=True)
    p.add_argument("--mix", type=float, default=1.0, help="mixup alpha for mixup_ricci, whose --lam is the flow strength")
    # lam: flow strength, or the smoothing amount / mixup alpha / weight decay for smooth, mixup, decay
    p.add_argument("--lam", type=float, default=0.0); p.add_argument("--seed", type=int, required=True)
    p.add_argument("--step_size", type=float, default=0.5); p.add_argument("--k", type=int, default=10)
    p.add_argument("--first_block", type=int, default=4); p.add_argument("--every", type=int, default=4)
    p.add_argument("--batch", type=int, default=256); p.add_argument("--lr", type=float, default=0.1); p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--steps", type=int, default=0, help="smoke tests only"); p.add_argument("--device", default="cuda")
    p.add_argument("--save_weights", action="store_true")
    a = p.parse_args()
    path = Path(a.out)
    if path.exists():
        print("exists", path); return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cfg, dev = SETTINGS[a.setting], a.device
    steps = a.steps or cfg["steps"]
    amp = lambda: torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda")
    m, s = (torch.tensor(v, device=dev)[None, :, None, None] for v in (MEAN, STD))
    norm = lambda x: ((x - m) / s).to(memory_format=torch.channels_last)

    X, y = load_cifar("cifar10", a.data, "train")
    tr, _ = split(y, cfg["fraction"]); _, va = split(y)
    given = noisy(y[tr], cfg["noise"], a.seed, 10)
    put = lambda v: torch.from_numpy(v).to(dev)
    Xtr, ytr, true = put(X[tr]), put(given), put(y[tr])
    Xva, yva = put(X[va]).float() / 255, put(y[va])

    if a.steps:  # smoke test: small evaluation sets
        Xva, yva, Xtr, ytr, true = Xva[:300], yva[:300], Xtr[:1000], ytr[:1000], true[:1000]
    torch.manual_seed(a.seed)                                   # same starting weights for every arm
    model = ResNet18().to(dev).to(memory_format=torch.channels_last)
    g = torch.Generator(dev).manual_seed(5000 + a.seed)         # same batches and crops for every arm
    shuffle = torch.Generator(dev).manual_seed(9000 + a.seed)   # only used by the random target
    is_flow = a.kind in ("ricci", "anti", "random", "keep", "shared", "mixup_ricci")
    mixing = a.kind in ("mixup", "mixup_ricci"); alpha = a.lam if a.kind == "mixup" else a.mix
    flow_kind = "ricci" if a.kind == "mixup_ricci" else a.kind
    smooth, wd = (a.lam if a.kind == "smooth" else 0.0), (a.lam if a.kind == "decay" else a.wd)
    beta = np.random.default_rng(7000 + a.seed)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=wd)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + np.cos(np.pi * (t - warm) / (steps - warm))))
    body = [q for n, q in model.named_parameters() if not n.startswith("head")]
    hist, flow, order, t0 = [], [], None, time.time()
    for t in range(steps):
        if order is None or len(order) < a.batch:
            order = torch.randperm(len(ytr), generator=g, device=dev)
        idx, order = order[:a.batch], order[a.batch:]
        x = norm(augment(Xtr[idx].float() / 255, g))
        use = is_flow and t % a.every == 0
        if mixing:  # the batch is already in random order, so reversing it pairs images at random
            w = float(beta.beta(alpha, alpha)); x = (w * x + (1 - w) * x.flip(0)).to(memory_format=torch.channels_last)
        with amp():
            o = model(x, features=use)
        o, feats = o if use else (o, None)
        ce = F.cross_entropy(o.float(), ytr[idx], label_smoothing=smooth)
        if mixing:
            ce = w * ce + (1 - w) * F.cross_entropy(o.float(), ytr[idx].flip(0))
        opt.zero_grad()
        ce.backward(retain_graph=use)
        if use:
            extra, stats = flow_loss(feats[a.first_block:], a.k, a.step_size, flow_kind, shuffle)
            ge = torch.autograd.grad(a.lam * extra, body, allow_unused=True)
            pairs = [(q, v) for q, v in zip(body, ge) if v is not None]
            n_ce = torch.sqrt(sum(q.grad.pow(2).sum() for q, _ in pairs)); n_ex = torch.sqrt(sum(v.pow(2).sum() for _, v in pairs))
            scale = (n_ce / n_ex.clamp(min=1e-12)).clamp(max=1.0)  # never larger than the CE gradient
            for q, v in pairs:
                q.grad.add_(v * scale)
            flow.append(torch.stack([extra.detach(), n_ex / n_ce.clamp(min=1e-12), torch.stack([c["corr"] for c in stats]).mean(), torch.stack([c["kappa_std"] for c in stats]).mean()]))
        opt.step(); sched.step()
        if (t + 1) % max(1, steps // 10) == 0:
            z = logits(model, Xva, norm, amp)
            rec = {"step": t + 1, "ce": ce.item(), "val_acc": (z.argmax(1) == yva).float().mean().item() * 100}
            if flow:
                f = torch.stack(flow); flow = []
                rec.update(flow_loss=f[:, 0].mean().item(), grad_ratio=f[:, 1].median().item(), capped=(f[:, 1] > 1).float().mean().item(), corr=f[:, 2].mean().item(), kappa_std=f[:, 3].mean().item())
            hist.append(rec); print(json.dumps(rec), flush=True)
            if not np.isfinite(rec["ce"]):
                raise SystemExit("training diverged")
    train_s = time.time() - t0
    z = logits(model, Xva, norm, amp)
    ztr = torch.cat([logits(model, c.float() / 255, norm, amp) for c in Xtr.split(5000)]).argmax(1)
    wrong = ytr != true
    res = {"args": vars(a), "steps": steps, "history": hist, "train_seconds": train_s, "val_acc": (z.argmax(1) == yva).float().mean().item() * 100, "val_ece": ece(z, yva), "val_nll": F.cross_entropy(z, yva).item(),
           "train_acc_given": (ztr == ytr).float().mean().item() * 100, "wrong_labels_fitted": (ztr == ytr)[wrong].float().mean().item() * 100 if wrong.any() else None}
    for e in (1, 2):
        res[f"val_pgd{e}"] = pgd(model, Xva[:1000], yva[:1000], norm, amp, e, steps=2 if a.steps else 20)
    if a.save_weights:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, path.with_suffix(".pt"))
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); os.replace(tmp, path)
    print(f"DONE {a.setting} {a.kind} lam {a.lam} seed {a.seed}: val {res['val_acc']:.2f} ece {res['val_ece']:.2f} in {train_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
