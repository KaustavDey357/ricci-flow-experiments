"""Head roles and head removal for one language model. Heads are ranked on validation texts, loss is measured on test texts."""
import os, sys
import numpy as np, torch
from models import *
from flow_stats import load_split

name = sys.argv[1]; out = f"results/heads/{name}.npz"
if os.path.exists(out): sys.exit()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(name); _, _, proj = parts(model)
s = load_split(name, "validation"); flow = np.nanmean(s["head"], 0) - np.nanmean(s["head_noise"], 0)     # negative = strong flow
L, H = flow.shape
# known head types, on random tokens repeated once
r = np.random.default_rng(0); half = r.integers(1000, 40000, (8, 50)); X = torch.tensor(np.hstack([half, half]))
with torch.no_grad(): A = [a.numpy() for a in model(input_ids=X, output_attentions=True).attentions]
def lag(a, k, lo): i = np.arange(max(lo, k), 100); return a[:, :, i, i - k].mean((0, 2))
roles = np.stack([np.stack([lag(a, 49, 50), lag(a, 1, 50), lag(a, 50, 50)]) for a in A]).transpose(1, 0, 2)   # induction, previous, duplicate
model.to(dev)
Xv = torch.tensor(windows(name, "validation", 120, seed=5, per_article=2)).to(dev); Xt = torch.tensor(windows(name, "test", 240, seed=6, per_article=4)).to(dev)

means = [None] * L; cnt = 0
def grab(l):
    def f(m, i): means[l] = (0 if means[l] is None else means[l]) + i[0].sum((0, 1))
    return f
hk = [p.register_forward_pre_hook(grab(l)) for l, p in enumerate(proj)]
with torch.no_grad():
    for b in Xv.split(30): model(input_ids=b); cnt += b.numel()
for h in hk: h.remove()
means = [m / cnt for m in means]; w = means[0].numel() // H; mask = np.zeros((L, H), bool)
def cut(l):
    def f(m, i):
        if not mask[l].any(): return None
        x = i[0].clone()
        for h in np.flatnonzero(mask[l]): x[..., h * w:(h + 1) * w] = means[l][h * w:(h + 1) * w]
        return (x,) + i[1:]
    return f
for l, p in enumerate(proj): p.register_forward_pre_hook(cut(l))
@torch.no_grad()
def loss(sel):
    """per-window loss with the chosen flat head indices removed"""
    mask[:] = False; mask.ravel()[list(sel)] = True; res = []
    for b in Xt.split(40):
        lp = model(input_ids=b).logits[:, :-1].float().log_softmax(-1); res.append(-lp.gather(-1, b[:, 1:, None])[..., 0].mean(1))
    return torch.cat(res).cpu().numpy()

n = round(.1 * L * H); order = np.argsort(flow.ravel()); top, bot = order[:n], order[-n:]
rng = np.random.default_rng(0); rand = [rng.choice(L * H, n, replace=False) for _ in range(100)]
def matched(sel): return [np.concatenate([l * H + rng.choice(H, c, replace=False) for l, c in enumerate(np.bincount(sel // H, minlength=L)) if c]) for _ in range(100)]
res = dict(flow=flow, roles=roles, base=loss([]), top=loss(top), bottom=loss(bot), top_idx=top, bottom_idx=bot,
           rand=np.array([loss(x) for x in rand]), top_matched=np.array([loss(x) for x in matched(top)]),
           bottom_matched=np.array([loss(x) for x in matched(bot)]), single=np.array([loss([k]).mean() for k in range(L * H)]).reshape(L, H))
os.makedirs("results/heads", exist_ok=True); np.savez(out, **res)
print(name, "base", res["base"].mean(), "top", res["top"].mean(), "bottom", res["bottom"].mean(), "random", res["rand"].mean(), flush=True)
