"""Pick each method's strength per benchmark: highest validation average accuracy on the tuning seed (100).
If the best value sits at the edge of its grid, the grid is extended by a factor of 10, at most twice."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D = Path(__file__).resolve().parent
R = D / "results"


def runs(ds, m):
    out = []
    for f in (R / "tuning" / ds).glob(f"{m}_s*/seed100.json"):
        r = json.loads(f.read_text())
        out.append((r["args"]["strength"], r["avg_acc"], r["forgetting"]))
    return sorted(out)


def settle(job):
    ds, m = job
    for _ in range(2):
        rs = runs(ds, m)
        top = max(rs, key=lambda v: v[1])[0]
        new = top * 10 if top == rs[-1][0] else top / 10 if top == rs[0][0] else None
        if new is None:
            break
        print("extending", ds, m, f"{new:g}", flush=True)
        subprocess.run([sys.executable, str(D / "run.py"), "--dataset", ds, "--method", m, "--strength", f"{new:g}",
                        "--seed", "100", "--no_flow", "--out", str(R / "tuning")], check=True)
    return job, runs(ds, m)


jobs = [(ds, m) for ds in ("mnist", "fmnist", "cifar10") for m in ("ewc", "si", "lwf")]
with ThreadPoolExecutor(2) as ex:
    res = list(ex.map(settle, jobs))
best, table = {}, ["| benchmark | method | strength | average accuracy | forgetting |", "|---|---|---|---|---|"]
for (ds, m), rs in res:
    top = max(rs, key=lambda v: v[1])[0]
    best[f"{ds} {m}"] = top
    for s, acc, fo in rs:
        table.append(f"| {ds} | {m} | {s:g}{' (chosen)' if s == top else ''} | {acc:.1f} | {fo:.1f} |")
(R / "chosen_strengths.json").write_text(json.dumps(best, indent=1))
(R / "tuning.md").write_text("\n".join(table) + "\n")
print("\n".join(table))
