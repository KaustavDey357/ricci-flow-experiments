"""Step 14: score every saved network once on the untouched test points. Refuses to run a second time."""
import json
from pathlib import Path
import torch, pandas as pd
from data import load
from surfaces import NAMES
from nets import Net
from run import ARMS, accuracy
HERE = Path(__file__).parent; OUT = HERE / "results/final_test.csv"
assert not OUT.exists(), "test points already scored"
held = {s: load(s, ("test",))["test"] for s in NAMES}; rows = []
for p in sorted((HERE / "results/runs").glob("*.json")):
    r = json.loads(p.read_text()); net = Net(32, **ARMS[r["arm"]]).double(); net.load_state_dict(torch.load(p.with_suffix(".pt")))
    rows.append({k: r[k] for k in ("surface", "arm", "seed", "val_acc")} | {"final_acc": accuracy(net, held[r["surface"]])})
D = pd.DataFrame(rows); D.to_csv(OUT, index=False); D["gap"] = D.final_acc - D.val_acc
print(len(D)); print(D.groupby("arm")[["val_acc", "final_acc", "gap"]].agg(["mean", "min", "max"]).round(3).to_string())
print(D[D.arm == "res01"].groupby("surface").final_acc.agg(["mean", "min"]).round(3))
