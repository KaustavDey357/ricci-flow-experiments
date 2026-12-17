"""One run of Idea 1: train one setting with one seed, then measure it. Resumes from its last checkpoint.
python train.py --setting ce --seed 0 --lr 0.1 --epochs 50 --out results/final"""
import argparse, json, math, os, sys, time
from pathlib import Path
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, losses, measure
from backbone import ResNet18

p = argparse.ArgumentParser()
p.add_argument("--setting", choices=[*losses.SETTINGS, "untrained"], required=True); p.add_argument("--seed", type=int, required=True)
p.add_argument("--lr", type=float, default=0.1); p.add_argument("--epochs", type=int, default=50); p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=512); p.add_argument("--no_flow", action="store_true"); p.add_argument("--max_steps", type=int, default=10 ** 9)
a = p.parse_args()
torch.set_num_threads(2); dev = "cuda"
d = Path(a.out) / a.setting / (f"lr{a.lr:g}_" * a.no_flow + f"seed{a.seed}"); d.mkdir(parents=True, exist_ok=True)
if (d / "done.json").exists(): print("already done", d); sys.exit()
torch.backends.cudnn.benchmark = True

X, y = data.load(); s = data.split(y)
ids = {k: torch.from_numpy(v) for k, v in s.items()}
Xg, yg, tr = X.to(dev), y.to(dev), ids["train"].to(dev)
lab = yg.clone()
if a.setting == "ce_randlab":
    lab = torch.randint(0, 10, (len(y),), generator=torch.Generator().manual_seed(10_000 + a.seed)).to(dev)
torch.manual_seed(a.seed)
net = ResNet18(64).to(dev).to(memory_format=torch.channels_last)
heads = losses.make_heads(a.setting).to(dev) if a.setting != "untrained" else torch.nn.ModuleDict()
params = list(net.parameters()) + list(heads.parameters())
steps = len(tr) // a.batch; total, warm = a.epochs * steps, 5 * steps
opt = torch.optim.SGD(params, a.lr, momentum=0.9, weight_decay=5e-4)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / max(1, total - warm)))))
scaler = torch.amp.GradScaler("cuda"); hist, start = [], 0
ck = d / "ckpt.pt"
if ck.exists():
    c = torch.load(ck, map_location=dev, weights_only=False)
    net.load_state_dict(c["net"]); heads.load_state_dict(c["heads"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"]); scaler.load_state_dict(c["scaler"])
    hist, start = c["hist"], c["epoch"]; print("resumed at epoch", start, flush=True)


def forward(x):
    with torch.autocast("cuda", torch.float16):
        return net(x.to(memory_format=torch.channels_last))


@torch.no_grad()
def val_loss():
    """The training loss on validation images, always with the same views and (for random labels) its own random labels."""
    net.eval(); heads.eval(); g = torch.Generator(device=dev).manual_seed(0); v, acc = [], []
    for b in ids["val"].to(dev).split(a.batch)[:9]:
        x = torch.cat([data.augment(Xg[b], g), data.augment(Xg[b], g)]); h = forward(x).float()
        v.append(float(losses.loss_fn(a.setting, heads, h, x, lab[b])))
        if "cls" in heads: acc.append(float((heads["cls"](forward(data.normalise(Xg[b])).float()).argmax(1) == lab[b]).float().mean()))
    return sum(v) / len(v), (sum(acc) / len(acc) if acc else None)


t0 = time.time()
for ep in range(start, a.epochs if a.setting != "untrained" else 0):
    net.train(); heads.train(); g = torch.Generator(device=dev).manual_seed(1_000_000 * (a.seed + 1) + ep)
    order = tr[torch.randperm(len(tr), generator=g, device=dev)]; tot = 0.0
    for i in range(min(steps, a.max_steps)):
        b = order[i * a.batch:(i + 1) * a.batch]
        b2 = b[torch.randperm(len(b), generator=g, device=dev)] if a.setting == "simclr_randpair" else b
        x = torch.cat([data.augment(Xg[b], g), data.augment(Xg[b2], g)])
        h = forward(x)
        with torch.autocast("cuda", torch.float16):
            loss = losses.loss_fn(a.setting, heads, h, x, lab[b])
        if not torch.isfinite(loss):
            json.dump({"failed": f"loss not finite at epoch {ep + 1}", "args": vars(a), "hist": hist}, open(d / "done.json", "w")); print("DIVERGED"); sys.exit()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 5.0); scaler.step(opt); scaler.update(); sch.step(); tot += float(loss.detach())
    vl, va = val_loss(); hist.append(dict(epoch=ep + 1, train=tot / min(steps, a.max_steps), val=vl, val_acc=va))
    print(a.setting, a.seed, f"epoch {ep + 1} train {hist[-1]['train']:.4f} val {vl:.4f} acc {va} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB", flush=True)
    if (ep + 1) % 5 == 0 or ep + 1 == a.epochs:
        torch.save(dict(net=net.state_dict(), heads=heads.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(), hist=hist, epoch=ep + 1), str(ck) + ".tmp")
        os.replace(str(ck) + ".tmp", ck)

if a.setting == "untrained":    # batch statistics need real values: set them from training images, weights untouched
    net.train()
    with torch.no_grad():
        for i in range(50): forward(data.normalise(Xg[tr[i * 512:(i + 1) * 512]]))
net.eval()
out = dict(args=vars(a), hist=hist, train_seconds=time.time() - t0)
out["probe_acc"] = measure.linear_probe(net, X[ids["train"]], y[ids["train"]], X[ids["val"]], y[ids["val"]], dev)
if not a.no_flow:
    t1 = time.time()
    for part in ("val", "train"):
        ix = ids["probe_" + part]; out["steps_" + part], out["layers_" + part] = measure.flow(net, X[ix], y[ix], dev)
    out["measure_seconds"] = time.time() - t1
torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, d / "net.pt")
tmp = d / "done.tmp"; tmp.write_text(json.dumps(out)); os.replace(tmp, d / "done.json"); ck.unlink(missing_ok=True)
print("DONE", d, "probe accuracy", round(out["probe_acc"], 4), f"{time.time() - t0:.0f}s", flush=True)
