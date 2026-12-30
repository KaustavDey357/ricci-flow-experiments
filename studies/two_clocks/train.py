"""Train one network and save its weights at 50 log-spaced steps. Resumes from the last finished epoch; finished runs are skipped."""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
import common as C

HERE = Path(__file__).resolve().parent
BASE_LR = {"resnet": 0.1, "plain": 0.1, "vit": 1e-3}


def checkpoint_steps(total, n=50):
    """0, then n - 1 distinct integer steps, evenly spaced on a log scale up to the last step."""
    m = n - 1
    while len(s := np.unique(np.geomspace(1, total, m).round().astype(int))) < n - 1: m += 1
    return [0] + s[np.linspace(0, len(s) - 1, n - 1).round().astype(int)].tolist()


def augment(x, g):
    n = len(x); p = F.pad(x, (4,) * 4)
    dx, dy = (torch.randint(0, 9, (n,), device=x.device, generator=g) for _ in range(2))
    flip = torch.rand(n, device=x.device, generator=g) < .5
    r = torch.arange(32, device=x.device)
    cols = torch.where(flip[:, None], 31 - r, r) + dx[:, None]; rows = r + dy[:, None]
    return p[torch.arange(n, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None],
             rows[:, None, :, None], cols[:, None, None, :]]


@torch.no_grad()
def accuracy(net, X, y):
    net.eval(); c = sum(int((net(X[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum()) for i in range(0, len(X), 1000))
    net.train(); return 100 * c / len(X)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--arch", required=True); a.add_argument("--seed", type=int, required=True)
    a.add_argument("--lr", type=float, required=True); a.add_argument("--sched", default="cosine")
    a.add_argument("--random_labels", action="store_true"); a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--out", required=True); a.add_argument("--device", default="cuda")
    a.add_argument("--max_steps", type=int, default=0, help="smoke test only"); a.add_argument("--limit", type=int, default=0)
    a = a.parse_args(); dev = a.device; torch.set_num_threads(2)
    out = HERE / a.out; out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists(): print("skip", out); return
    X, y = C.load_train(os.environ.get("CIFAR_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")))
    tr, va, _ = C.split_indices(y)
    if a.limit: tr, va = tr[:a.limit], va[:a.limit]
    st = json.loads((HERE / "ml_pipeline/pixel_stats.json").read_text())
    norm = lambda i: ((torch.tensor(X[i]).float() / 255 - torch.tensor(st["mean"]).view(1, 3, 1, 1)) / torch.tensor(st["std"]).view(1, 3, 1, 1)).to(dev)
    Xt, yt, Xv, yv = norm(tr), torch.tensor(y[tr], device=dev), norm(va), torch.tensor(y[va], device=dev)
    if a.random_labels: yt = yt[torch.tensor(np.random.default_rng(1000 + a.seed).permutation(len(yt)), device=dev)]
    torch.manual_seed(a.seed); net = C.make_net(a.arch).to(dev)
    B = 128; per = len(Xt) // B; total = a.max_steps or per * a.epochs
    if a.arch == "vit": opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.05)
    else: opt = torch.optim.SGD(net.parameters(), a.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    warm = 5 * per if a.arch == "vit" else 0
    f = lambda s: min(1, (s + 1) / warm) if s < warm else (1 if a.sched == "constant" else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, f)
    want = set(checkpoint_steps(total)); saved, log, step, ep, spent = {}, [], 0, 0, 0.0
    snap = lambda: {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if (out / "resume.pt").exists():
        r = torch.load(out / "resume.pt", map_location=dev, weights_only=False)
        net.load_state_dict(r["net"]); opt.load_state_dict(r["opt"]); sch.load_state_dict(r["sch"])
        saved, log, step, ep, spent = {k: {n: t.cpu() for n, t in v.items()} for k, v in r["saved"].items()}, r["log"], r["step"], r["ep"], r["spent"]
    else: saved[0] = snap()
    net.train(); t0 = time.time()
    while step < total:
        g = torch.Generator(device=dev).manual_seed(a.seed * 10007 + ep); perm = torch.randperm(len(Xt), device=dev, generator=g)
        hit = torch.zeros((), device=dev); ls = torch.zeros((), device=dev); n0 = step
        for b in range(per):
            if step >= total: break
            i = perm[b * B:(b + 1) * B]; o = net(augment(Xt[i], g)); l = F.cross_entropy(o, yt[i])
            opt.zero_grad(set_to_none=True); l.backward(); opt.step(); sch.step(); step += 1
            hit += (o.argmax(1) == yt[i]).sum(); ls += l.detach()
            if step in want: saved[step] = snap()
        ep += 1
        log.append(dict(epoch=ep, step=step, loss=float(ls) / (step - n0), train_acc=100 * float(hit) / ((step - n0) * B), val_acc=accuracy(net, Xv, yv)))
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), saved=saved, log=log, step=step, ep=ep, spent=spent + time.time() - t0), out / "resume.tmp")
        os.replace(out / "resume.tmp", out / "resume.pt")
    assert set(saved) == want, (len(saved), len(want))
    torch.save(saved, out / "ckpt.tmp"); os.replace(out / "ckpt.tmp", out / "ckpt.pt")
    (out / "done.json").write_text(json.dumps(dict(args=vars(a), steps=sorted(saved), log=log, seconds=spent + time.time() - t0)))
    (out / "resume.pt").unlink(missing_ok=True)
    print("done", a.out, log[-1], f"{spent + time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
