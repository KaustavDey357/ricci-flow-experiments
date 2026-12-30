"""First round of the multiclass / Transformer experiments (10 seeds), run sequentially.

Launch from the repository root:  python experiments/first_round.py
Progress is appended to results/first_round.log; finished runs are skipped on restart.
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = [sys.executable, os.path.join(ROOT, "experiments", "run_sweep.py")]
MULTI_REAL = ["MNIST-4", "MNIST-10", "FMNIST-10", "CIFAR-10"]
BINARY_REAL = ["MNIST-1v7", "MNIST-6v9", "FMNIST-SvS", "FMNIST-SvD", "CIFAR-CvP"]
SYNTH = ["Circles-3", "Spirals-3", "Tori-3"]

STEPS = [
    # Sec. 4.1 / 4.2: multiclass MLPs, the paper's width x depth grid
    ["analyze", "--model", "mlp", "--datasets", *MULTI_REAL],
    # Sec. 4.1 / 4.2 / 4.4: ViT on the paper's binary tasks and on the multiclass tasks, depth 2-8
    ["analyze", "--model", "vit", "--datasets", *BINARY_REAL, *MULTI_REAL, "--depths", "2", "4", "6", "8"],
    # Synthetic multiclass sets, MLP grid
    ["analyze", "--model", "mlp", "--datasets", *SYNTH],
    # Sec. 4.3: training dynamics
    ["overfit", "--model", "mlp", "--datasets", "MNIST-10", "FMNIST-10", "--widths", "50", "--depths", "7",
     "--epochs", "2000", "--every", "50"],
    ["overfit", "--model", "vit", "--datasets", "MNIST-10", "FMNIST-10", "--depths", "4",
     "--epochs", "60", "--every", "2"],
    # Sec. 4.4: depth sweeps for layer Ricci coefficients
    ["analyze", "--model", "mlp", "--datasets", "MNIST-10", "FMNIST-10", "--widths", "25",
     "--depths", "4", "6", "8", "12", "14", "16"],
    ["analyze", "--model", "vit", "--datasets", "MNIST-10", "FMNIST-10", "--depths", "12"],
]

# CPU threads for the curvature / kNN work; the GPU does the training. Leaves the other cores free for
# experiments running alongside (e.g. the CPU-only Ricci-flow-training sweep in WSL).
CPU_THREADS = os.environ.get("RICCI_CPU_THREADS", "6")
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[var] = CPU_THREADS


def prevent_sleep():
    """Ask Windows not to idle-sleep while this driver runs (released automatically when it exits).

    Does not stop sleep from closing the lid or choosing Sleep manually.
    """
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


if __name__ == "__main__":
    prevent_sleep()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    log_path = os.path.join(ROOT, "results", "first_round.log")
    for step in STEPS:
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n### {' '.join(step)}\n")
            log.flush()
            subprocess.run(RUN + step + ["--seeds", "10"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("\n### FIRST ROUND FINISHED\n")
