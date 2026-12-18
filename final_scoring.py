"""Step 14: the 12 finished networks on all 10,000 official CIFAR-10 images, once. A network that has a score is never scored again."""
import json, pickle, time
from pathlib import Path
import numpy as np, torch
from data import ROOT
from part_bcd import RUNS, net_at
from train_b import amp, pgd
OUT = Path(__file__).parent / "results" / "official"; OUT.mkdir(exist_ok=True)
d = pickle.load(open(ROOT / "test_batch", "rb"), encoding="latin1")
X = torch.tensor(d["data"]).view(-1, 3, 32, 32).cuda(); Y = torch.tensor(d["labels"]).cuda()
for s in range(3):
    for a in ("standard", "noise", "adv4", "adv8"):
        f = OUT / f"{a}_s{s}.json"
        if f.exists(): continue
        t = time.time(); net = net_at(f"{a}_s{s}", 30).cuda(); torch.manual_seed(0); r = dict(arm=a, seed=s)
        for nm, eps in (("clean", 0), ("pgd20_4", 4 / 255), ("pgd20_8", 8 / 255)):
            ok = 0
            for x, y in zip(X.split(250), Y.split(250)):
                x = x.float() / 255; z = pgd(net, x, y, eps, 20, eps / 4) if eps else x
                with torch.no_grad(), amp(): ok += int((net(z).argmax(1) == y).sum())
            r[nm] = ok / len(Y)
        json.dump(r, open(f, "w")); print(r, round(time.time() - t), "s", flush=True)
print("OFFICIAL SCORING FINISHED")
