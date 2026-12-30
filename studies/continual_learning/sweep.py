"""Tune every method on seed 100 (validation images), then run seeds 0, 1, 2 with the chosen strength.
    python sweep.py <workers> <dataset> [<dataset> ...]
Rule, fixed before any run: take the strength with the highest validation average accuracy. If it is at
the edge of the grid, extend the grid by one factor of 10, at most twice. Finished runs are skipped."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
GRID = {"ricci": [.001, .01, .1, 1.], "lengths": [.001, .01, .1, 1.], "rel": [.1, 1., 10., 100.], "feat": [.1, 1., 10., 100.]}
METHODS = [f"{k}_{w}" for k in GRID for w in ("new", "mem")]
workers = int(sys.argv[1])
env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

def run(job):
    ds, m, s, seed, stage = job
    r = subprocess.run(["nice", "-n", "10", sys.executable, str(HERE / "run_cl.py"), "--dataset", ds, "--method", m, "--strength", str(s), "--seed", str(seed),
                        "--out", str(HERE / "results" / stage)] + (["--save"] if stage == "final" else []), env=env, capture_output=True, text=True)
    print((r.stdout.strip() or r.stderr[-600:]).splitlines()[-1], flush=True)

def score(ds, m, s):
    f = HERE / "results/tuning" / ds / f"{m}_s{s:g}" / "seed100.json"
    return json.loads(f.read_text())["avg_acc"] if f.exists() else -1

with ThreadPoolExecutor(workers) as pool:
    for ds in sys.argv[2:]:
        grids = {m: list(GRID[m.split("_")[0]]) for m in METHODS}
        list(pool.map(run, [(ds, m, s, 100, "tuning") for m in METHODS for s in grids[m]]))
        for _ in range(2):
            new = []
            for m, g in grids.items():
                best = max(g, key=lambda s: score(ds, m, s))
                if best in (min(g), max(g)):
                    s = float(f"{best * 10 if best == max(g) else best / 10:g}")
                    g.append(s); new.append((ds, m, s, 100, "tuning"))
            list(pool.map(run, new))
        chosen = {m: max(g, key=lambda s: score(ds, m, s)) for m, g in grids.items()}
        (HERE / "results" / f"chosen_{ds}.json").write_text(json.dumps(chosen, indent=1))
        print(ds, "chosen", chosen, flush=True)
        list(pool.map(run, [(ds, m, s, seed, "final") for seed in (0, 1, 2) for m, s in list(chosen.items()) + [("finetune", 1.0)]]))
