"""Step 14: score the saved final networks of this study ONCE on the official held-out images.
Refuses to run twice. Head accuracy after task 5, accuracy just after learning, and a fresh linear
classifier fitted on 2,000 training images per old task."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REPO, OUT = Path(sys.argv[1]), HERE / "results/official_scores.json"
if OUT.exists():
    sys.exit("already scored once: " + str(OUT))
sys.path[:0] = [str(HERE), str(HERE / "shared"), str(REPO)]
import torch
from cl_data import load_raw, task_split
from tracking_run import Net, accuracy, linear_probe
torch.set_num_threads(6)
res = {}
for ds in ("fmnist", "mnist", "cifar10"):
    raw = load_raw(ds, REPO / "data"); (X, y), (Xo, yo) = raw["train"], raw["official_test"]
    f = lambda A: torch.from_numpy(A).float() / 255
    data = []
    for t, (tr, _, _) in enumerate(task_split(y)):
        m = yo // 2 == t
        data.append({"X": f(X[tr]), "y": torch.tensor(y[tr] % 2).float(), "Xv": f(Xo[m]), "yv": torch.tensor(yo[m] % 2).float()})
    net = Net(data[0]["X"].shape[1])
    for pt in sorted((HERE / "results/final" / ds).glob("*/seed[012].pt")):
        S, just = torch.load(pt), []
        for t in range(5):
            net.load_state_dict(S[t]); just.append(accuracy(net, data[t]["Xv"], data[t]["yv"], t))
        last = [accuracy(net, d["Xv"], d["yv"], t) for t, d in enumerate(data)]
        rng = np.random.default_rng(1234)
        probe = [linear_probe(net, d, rng) for d in data[:4]]
        r = {"avg_acc": float(np.mean(last)), "forgetting": float(np.mean(np.array(just[:4]) - last[:4])), "old_probe": float(np.mean(probe)), "per_task": last, "just": just}
        res[f"{ds}/{pt.parent.name}/{pt.stem}"] = r
        print(f"{ds:8s}{pt.parent.name:20s}{pt.stem} avg {r['avg_acc']:5.1f} forgetting {r['forgetting']:5.1f} probe {r['old_probe']:5.1f}", flush=True)
OUT.write_text(json.dumps(res, indent=1))
