"""Step 14: score the 63 saved networks once on the official images. Refuses to run twice."""
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, torch
from run import N_TASKS, REPO, Net, accuracy, load_raw

D = Path(__file__).resolve().parent
OUT = D / "results/official.json"
if OUT.exists():
    sys.exit("official images were already used; see results/official.json")
files = sorted((D / "results/final").glob("*/*/seed*.pt"))
assert len(files) == 63, len(files)
states = {f: torch.load(f) for f in files}          # every file must load before the images are touched
assert all(len(s) == N_TASKS for s in states.values())
torch.set_num_threads(4)
rows = []
for ds in ("mnist", "fmnist", "cifar10"):
    X, y = load_raw(ds, REPO / "data")["official_test"]
    X, y = torch.from_numpy(np.array(X)).float() / 255, torch.tensor(y)
    idx = [torch.where(y // 2 == t)[0] for t in range(N_TASKS)]
    net = Net(X.shape[1])
    for f, st in states.items():
        if f.parts[-3] != ds:
            continue
        acc = []
        for s in st:
            net.load_state_dict(s)
            acc.append([accuracy(net, X[i], (y[i] % 2).float(), t) for t, i in enumerate(idx)])
        val = json.loads(f.with_suffix(".json").read_text())
        A = np.array(acc)
        rows.append(dict(dataset=ds, method=val["args"]["method"], seed=val["args"]["seed"], avg_acc=A[-1].mean(),
                         forgetting=float(np.mean([A[t, t] - A[-1, t] for t in range(4)])), learned_acc=float(np.mean(np.diag(A))),
                         val_avg_acc=val["avg_acc"], val_forgetting=val["forgetting"], acc_by_stage=acc))
OUT.write_text(json.dumps({"scored": datetime.now().isoformat(timespec="seconds"), "runs": rows}))
R = pd.DataFrame(rows).drop(columns="acc_by_stage")
R.to_csv(D / "results/official.csv", index=False)
T = R.groupby(["dataset", "method"])[["avg_acc", "forgetting", "learned_acc", "val_avg_acc", "val_forgetting"]].agg(["mean", "std"])
print(T.round(1).to_string())
print("largest gap between validation and official 3-seed means:", round(float((T["avg_acc"]["mean"] - T["val_avg_acc"]["mean"]).abs().max()), 2), "accuracy;", round(float((T["forgetting"]["mean"] - T["val_forgetting"]["mean"]).abs().max()), 2), "forgetting")
