"""Tune (seed 100, validation only), then the 24 final runs. Resumable. Run: python sweep.py
Before each run: hold ~/.ricciflow_gpu.lock for that one run
(same protocol as flow_regularizer/sweep.py), so the studies take turns on the GPU."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; LOCK = Path(os.environ.get("RICCI_GPU_LOCK", Path.home() / ".ricciflow_gpu.lock"))
GRID = {"resnet": [0.03, 0.1, 0.3], "plain": [0.03, 0.1, 0.3], "vit": [3e-4, 1e-3, 3e-3]}
log = lambda *m: print(time.strftime("%Y-%m-%d %H:%M:%S"), *m, flush=True)


def busy():
    return False  # on the laptop this waited for a Windows job; the GPU lock alone decides now


def run(out, arch, seed, lr, *extra):
    for attempt in range(3):
        while not (HERE / out / "done.json").exists():
            while busy(): time.sleep(300)
            with open(LOCK, "w") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                if busy(): continue
                log("start", out)
                r = subprocess.run([sys.executable, "train.py", "--arch", arch, "--seed", str(seed), "--lr", str(lr), "--out", out, *extra], cwd=HERE)
                log("end", out, "exit code", r.returncode)
            time.sleep(5)  # let a waiting study take the lock
            break
        if (HERE / out / "done.json").exists(): return
    log("FAILED", out)


def main():
    for arch, lrs in GRID.items():
        for lr in lrs: run(f"results/tuning/{arch}_lr{lr}", arch, 100, lr)
    best = {}
    for arch, lrs in GRID.items():
        acc = {lr: json.loads((HERE / f"results/tuning/{arch}_lr{lr}/done.json").read_text())["log"][-1]["val_acc"] for lr in lrs}
        best[arch] = max(acc, key=acc.get); log("tuning", arch, acc, "chosen", best[arch])
    (HERE / "results/chosen_lr.json").write_text(json.dumps(best))
    for seed in (0, 1, 2):
        for arch in GRID: run(f"results/final/{arch}/seed{seed}", arch, seed, best[arch])
        for arch in ("resnet", "vit"): run(f"results/final/{arch}_random/seed{seed}", arch, seed, best[arch], "--random_labels")
        b = best["resnet"]
        run(f"results/final/resnet_lrlow/seed{seed}", "resnet", seed, round(b / 3, 6)); run(f"results/final/resnet_lrhigh/seed{seed}", "resnet", seed, round(b * 3, 6))
        run(f"results/final/resnet_constant/seed{seed}", "resnet", seed, b, "--sched", "constant")
    log("ALL RUNS FINISHED")


if __name__ == "__main__":
    (HERE / "results").mkdir(exist_ok=True)
    me = open(HERE / "results/.sweep.lock", "w")
    try: fcntl.flock(me, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: sys.exit("sweep already running")
    main()
