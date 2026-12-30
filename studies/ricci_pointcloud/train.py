"""One training run. Skips itself if its result file exists. Scores validation shapes only."""
import argparse, json, math, os, time
import numpy as np, torch
from models import Denoiser, Completer, chamfer
from ricci_layer import FlowLayer, ARMS
from tasks import make_noisy, make_partial
a = argparse.ArgumentParser(); a.add_argument("--task", choices=("denoise", "complete"), required=True); a.add_argument("--arm", choices=ARMS, required=True)
a.add_argument("--seed", type=int, required=True); a.add_argument("--lr", type=float, required=True); a.add_argument("--eta0", type=float, default=.5)
a.add_argument("--steps", type=int, default=4000); a.add_argument("--out", required=True); a = a.parse_args()
if os.path.exists(a.out + ".json"): raise SystemExit("done already")
torch.set_num_threads(2); torch.manual_seed(a.seed); dev = "cuda"; D = np.load("data/subset.npz")
X, V = (torch.from_numpy(D[s]).to(dev) for s in ("train", "val")); corrupt = make_noisy if a.task == "denoise" else make_partial
net = (Denoiser if a.task == "denoise" else Completer)(a.arm).to(dev)
flows = [m for m in net.modules() if isinstance(m, FlowLayer)]
for m in flows: m.raw.data.fill_(math.log(math.expm1(a.eta0)))
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
g = torch.Generator(dev).manual_seed(a.seed); log, t0 = [], time.time()
for step in range(a.steps):
    y = X[torch.randint(len(X), (16,), device=dev, generator=g)]; o = net(corrupt(y, g))
    loss = chamfer(o, y).mean() if a.task == "denoise" else chamfer(o[0], y).mean() + chamfer(o[1], y).mean()
    opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
    if step % 100 == 0 or step == a.steps-1:
        log.append([step, loss.item(), gn.item()] + [m.eta.item() for m in flows]); print(*[round(v, 5) for v in log[-1]], flush=True)
        if not math.isfinite(log[-1][1]): break
train_s = time.time()-t0; net.eval(); res = {}
def spacing(p):
    d = torch.cdist(p, p); d.diagonal(dim1=1, dim2=2).fill_(9.); n = d.min(2).values; return n.std(1)/n.mean(1)
for level in ((.01, .02, .03, .05) if a.task == "denoise" else (.25, .5)):
    ge = torch.Generator(dev).manual_seed(999); torch.manual_seed(999); R = {k: [] for k in ("cd", "to_shape", "spacing", "cd_input")}
    with torch.no_grad():
        for y in V.split(16):
            x = corrupt(y, ge, level); o = net(x); o = o if a.task == "denoise" else o[1]
            R["cd"].append(chamfer(o, y)); R["cd_input"].append(chamfer(x, y)); R["to_shape"].append(torch.cdist(o, y).min(2).values.mean(1)); R["spacing"].append(spacing(o))
    res[str(level)] = {k: torch.cat(v).cpu().numpy().round(6).tolist() for k, v in R.items()}
os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(net.state_dict(), a.out + ".pt")
json.dump(dict(config=vars(a), seconds=train_s, log=log, val=res, eta=[m.eta.item() for m in flows]), open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out + ".json")
print(a.out, {l: round(float(np.mean(r["cd"])), 5) for l, r in res.items()}, f"{train_s:.0f}s")
