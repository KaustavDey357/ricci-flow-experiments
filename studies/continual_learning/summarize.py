"""Table of the 3 final seeds per benchmark (validation images). Reads this study and the tracking study.
    python summarize.py [dataset ...]"""
import json, sys
from pathlib import Path
from statistics import mean, stdev
HERE = Path(__file__).resolve().parent
THEIRS = HERE.parent / "cl_ricci_tracking/results/final"
for ds in sys.argv[1:] or ("fmnist", "mnist", "cifar10"):
    rows = []
    for src, root in (("here", HERE / "results/final"), ("tracking", THEIRS)):
        for d in sorted((root / ds).glob("*")) if (root / ds).exists() else []:
            runs = []
            for f in sorted(d.glob("seed[012].json")):
                try: r = json.loads(f.read_text())
                except ValueError: print("unreadable", f); continue
                runs.append((r["avg_acc"], r["forgetting"], mean(r["probe_acc"][-1][:4])))
            if runs:
                a, f, p = zip(*runs)
                rows.append((mean(a), d.name, src, stdev(a) if len(a) > 1 else 0, mean(f), mean(p), [round(v, 1) for v in a]))
    print(f"\n{ds}: method | source | avg acc | sd | forgetting | old-task probe | per seed")
    for a, n, s, sd, f, p, v in sorted(rows, reverse=True):
        print(f"{n:22s} {s:9s} {a:5.1f} {sd:5.1f} {f:5.1f} {p:5.1f}  {v}")
