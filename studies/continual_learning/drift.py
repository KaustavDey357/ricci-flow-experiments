"""How well was the Ricci flow of old tasks really kept? Compares each saved network just after learning
task t with the same network after task 5, on 200 validation images of task t. Validation images only."""
import json, sys
from pathlib import Path
from statistics import mean
HERE = Path(__file__).resolve().parent
REPO = Path(sys.argv[1])
sys.path[:0] = [str(HERE), str(HERE / "shared"), str(REPO)]
import torch
from cl_data import load_raw, task_split
from tracking_run import Net
from flow_preserve import flow_signature, preserve_flow
torch.set_num_threads(4)
out = {}
for ds in ("fmnist", "mnist", "cifar10"):
    X, y = load_raw(ds, REPO / "data")["train"]
    val = [torch.from_numpy(X[p[2][::max(1, len(p[2]) // 200)][:200]]).float() / 255 for p in task_split(y)]
    del X
    for d in sorted((HERE / "results/final" / ds).iterdir()):
        for f in sorted(d.glob("seed*.pt")):
            S = torch.load(f); net = Net(val[0].shape[1]); drift = []
            r = json.loads(f.with_suffix(".json").read_text())
            for t in range(4):
                with torch.no_grad():
                    net.load_state_dict(S[t]); old = net.features(val[t])
                    net.load_state_dict(S[4]); new = net.features(val[t])
                    sig = flow_signature(old, 15)
                    drift.append((float(preserve_flow(new, sig, 15, True, False)), float(preserve_flow(new, sig, 15, False, True)),
                                  mean(float(((a - b) ** 2).mean() / (a.var() + 1e-4)) for a, b in zip(old[1:], new[1:]))))
            c, e, h = (mean(v) for v in zip(*drift))
            out[f"{ds}/{d.name}/{f.stem}"] = {"curvature": c, "expansion": e, "features": h, "avg_acc": r["avg_acc"]}
            print(f"{ds:8s}{d.name:20s}{f.stem} curvature change {c:6.2f} edge-length change {e:6.2f} feature change {h:7.2f} | old-task accuracy now {[round(v) for v in r['val_acc'][-1][:4]]} fresh classifier {[round(v) for v in r['probe_acc'][-1][:4]]}", flush=True)
(HERE / "results/drift.json").write_text(json.dumps(out, indent=1))
