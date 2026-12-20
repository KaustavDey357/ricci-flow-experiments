"""Stage 1, resumable: tune strengths on seed 100, then run seeds 0-2. Run in WSL:
  python sweep.py <data dir>
Before each run it waits until first_round.py (Windows) is not running, then holds
~/.ricciflow_gpu.lock for that one run, so studies using the same lock take turns."""
import fcntl, json, subprocess, sys, time
from pathlib import Path
HERE, DATA = Path(__file__).resolve().parent, sys.argv[1]
OUT, LOCK = HERE / "results", Path.home() / ".ricciflow_gpu.lock"
KINDS, LAMS, SETTINGS = ["ricci", "anti", "random", "keep"], [0.1, 1.0, 10.0], ["small10", "noise40"]

def log(*m):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *m, flush=True)

def sweep_running():
    return False  # first_round.py finished on 2026-12-17; the GPU lock alone decides now
    c = "@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'first_round.py|run_sweep.py' }).Count"
    try:
        return int(subprocess.run(["powershell.exe", "-NoProfile", "-Command", c], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL).stdout.strip()) > 0
    except Exception as e:
        log("could not check the other run, waiting:", repr(e)); return True

def run(setting, kind, lam, seed, stage):
    path = OUT / stage / setting / (kind if stage != "tune" else f"{kind}_lam{lam}") / f"seed{seed}.json"
    for attempt in range(3):
        if path.exists():
            return
        while sweep_running():
            time.sleep(300)
        with open(LOCK, "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if sweep_running():
                continue_wait = True
            else:
                continue_wait = False
                log("start", stage, setting, kind, lam, "seed", seed)
                cmd = [sys.executable, str(HERE / "train.py"), "--data", DATA, "--out", str(path), "--setting", setting, "--kind", kind, "--lam", str(lam), "--seed", str(seed)]
                r = subprocess.run(cmd + (["--save_weights"] if stage != "tune" else []))
                log("end, exit code", r.returncode)
        time.sleep(300 if continue_wait else 5)  # give waiting studies a chance to take the lock

def best(setting, kind, LAMS=LAMS):
    s = {}
    for lam in LAMS:
        p = OUT / "tune" / setting / f"{kind}_lam{lam}" / "seed100.json"
        if p.exists():
            s[lam] = json.loads(p.read_text())["val_acc"]
    missing = [l for l in LAMS if l not in s]
    if missing:
        raise SystemExit(f"tuning incomplete for {setting} {kind}: {missing}")
    lam = max(s, key=s.get); log("chosen", setting, kind, lam, s); return lam

def confirm():
    """Follow-up on 40% wrong labels: new seeds 3-5, standard regularizers, shared-neighbour control."""
    st, grid = "noise40", {"ricci": [30.0], "shared": [1.0, 10.0, 30.0], "smooth": [0.1, 0.2, 0.4], "mixup": [0.2, 0.5, 1.0], "decay": [1e-3, 2e-3, 4e-3]}
    for k, lams in grid.items():
        for lam in lams:
            run(st, k, lam, 100, "tune")
    grid["ricci"] = LAMS + [30.0]
    chosen = {"ce": 0.0, "random": 0.1, "keep": 0.1, **{k: best(st, k, v) for k, v in grid.items()}}  # random, keep: from stage 1
    (OUT / "chosen_confirm.json").write_text(json.dumps(chosen))
    for seed in (3, 4, 5):
        for k, lam in chosen.items():
            run(st, k, lam, seed, "confirm")
    log("CONFIRMATION COMPLETE")

def combine():
    """Does the Ricci target add anything on top of mixup (alpha 1)? Same seeds and mixes as the mixup runs."""
    st, k, lams = "noise40", "mixup_ricci", [3.0, 10.0, 30.0]
    for lam in lams:
        run(st, k, lam, 100, "tune")
    lam = best(st, k, lams)
    for seed in (3, 4, 5):
        run(st, k, lam, seed, "confirm")
    log("COMBINATION COMPLETE")

if len(sys.argv) > 2 and sys.argv[2] == "combine":
    combine(); raise SystemExit
if len(sys.argv) > 2 and sys.argv[2] == "confirm":
    confirm(); raise SystemExit
for st in SETTINGS:
    for lam in LAMS:
        for k in KINDS:
            run(st, k, lam, 100, "tune")
    chosen = {k: best(st, k) for k in KINDS}
    (OUT / f"chosen_{st}.json").write_text(json.dumps(chosen))
    for seed in (0, 1, 2):
        run(st, "ce", 0.0, seed, "final")
        for k in KINDS:
            run(st, k, chosen[k], seed, "final")
log("STAGE 1 COMPLETE")
