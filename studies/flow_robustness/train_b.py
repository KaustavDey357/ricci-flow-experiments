"""Part B: one network per call. python train_b.py ARM SEED [--epochs 30] ; ARM in standard, noise, adv4, adv8.
Saves weights at 10 points of training, validation scores at the end, and a resume file after every epoch."""
import argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F
from data import split
from preact_resnet import PreActResNet18
OUT = Path(__file__).resolve().parents[2] / "runs" / "flow_robustness"; CKPT = (0, 1, 2, 3, 5, 8, 12, 18, 24, 30)
EPS = {"adv4": 4 / 255, "adv8": 8 / 255}
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def pgd(net, x, y, eps, steps, step):
    d = torch.empty_like(x).uniform_(-eps, eps)
    for _ in range(steps):
        d.requires_grad_()
        with amp():
            loss = F.cross_entropy(net((x + d).clamp(0, 1)), y)
        g, = torch.autograd.grad(loss, d)
        d = (d.detach() + step * g.sign()).clamp(-eps, eps)
    return (x + d).clamp(0, 1).detach()


def augment(x):
    n = len(x); p = F.pad(x, (4,) * 4)
    i, j = torch.randint(0, 9, (2, n), device=x.device); r = torch.arange(32, device=x.device)
    p = p[torch.arange(n, device=x.device)[:, None, None], :, (i[:, None] + r)[:, :, None], (j[:, None] + r)[:, None, :]].permute(0, 3, 1, 2)
    return torch.where((torch.rand(n, device=x.device) < .5)[:, None, None, None], p.flip(3), p)


def scores(net, X, y):
    net.eval(); r = {}
    for nm, f, n in (("clean", lambda a, b: a, 5000), ("noise0.1", lambda a, b: (a + .1 * torch.randn_like(a)).clamp(0, 1), 5000),
                     ("pgd20_4", lambda a, b: pgd(net, a, b, 4 / 255, 20, 1 / 255), 2000), ("pgd20_8", lambda a, b: pgd(net, a, b, 8 / 255, 20, 2 / 255), 2000)):
        ok = 0
        for a, b in zip(X[:n].split(250), y[:n].split(250)):
            z = f(a.float() / 255, b)
            with torch.no_grad(), amp():
                ok += int((net(z).argmax(1) == b).sum())
        r[nm] = ok / n
    return r


def main():
    p = argparse.ArgumentParser(); p.add_argument("arm"); p.add_argument("seed", type=int); p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--stop", type=int, default=0, help="stop after this many epochs (timing only)")
    a = p.parse_args(); D = OUT / f"{a.arm}_s{a.seed}"; D.mkdir(parents=True, exist_ok=True)
    if (D / "done.json").exists():
        print("already done", D.name); return
    torch.backends.cudnn.benchmark = True; torch.set_num_threads(2)
    (Xt, yt), (Xv, yv) = [(X.cuda(), y.cuda()) for X, y in split()]
    torch.manual_seed(a.seed); net = PreActResNet18().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(net.parameters(), .1, momentum=.9, weight_decay=5e-4, nesterov=True)
    n = len(Xt) // 128; sch = torch.optim.lr_scheduler.OneCycleLR(opt, .1, total_steps=n * a.epochs, pct_start=.2)
    save = lambda e: torch.save({k: v.cpu().clone() for k, v in net.state_dict().items()}, D / f"e{e:02d}.pt")
    e0, log = 0, []
    if (D / "resume.pt").exists():
        s = torch.load(D / "resume.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"]); e0, log = s["epoch"], s["log"]
        torch.set_rng_state(s["cpu"]); torch.cuda.set_rng_state(s["cuda"])
    else:
        save(0)
    for e in range(e0, a.epochs):
        net.train(); t = time.time(); tot = ok = 0.
        for ix in torch.randperm(len(Xt), device="cuda")[:n * 128].split(128):
            x, y = augment(Xt[ix].float() / 255).to(memory_format=torch.channels_last), yt[ix]
            if a.arm == "noise":
                x = (x + .1 * torch.randn_like(x)).clamp(0, 1)
            elif a.arm in EPS:
                x = pgd(net, x, y, EPS[a.arm], 7, EPS[a.arm] / 4)
            with amp():
                out = net(x); loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            tot += loss.detach(); ok += (out.argmax(1) == y).sum()
        log.append(dict(epoch=e + 1, loss=float(tot) / n, acc=float(ok) / n / 128, sec=time.time() - t)); print(a.arm, a.seed, log[-1], flush=True)
        if e + 1 in CKPT or e + 1 == a.epochs:
            save(e + 1)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), epoch=e + 1, log=log, cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), D / "resume.tmp")
        (D / "resume.tmp").rename(D / "resume.pt")
        if a.stop and e + 1 >= a.stop:
            print("stopped for timing", torch.cuda.max_memory_allocated() // 2**20, "MiB"); return
    r = scores(net, Xv, yv); print(a.arm, a.seed, r, flush=True)
    json.dump(dict(arm=a.arm, seed=a.seed, scores=r, log=log), open(D / "done.json", "w")); (D / "resume.pt").unlink()


if __name__ == "__main__":
    main()
