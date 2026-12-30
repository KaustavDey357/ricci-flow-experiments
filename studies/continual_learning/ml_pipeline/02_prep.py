"""Steps 4-8: build the shared splits and check them. No images from the official held-out files are used here.
Run in WSL: python 02_prep.py <repo data dir>"""
import sys
from pathlib import Path
import numpy as np
STATE = Path(__file__).parent
sys.path[:0] = [str(STATE), str(STATE.parent / "shared")]
import guard
from cl_data import load_raw, task_split
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, n in zip(ax, ("mnist", "fmnist", "cifar10")):
    X, y = load_raw(n, sys.argv[1])["train"]
    parts = task_split(y)
    tr, va = [p[0] for p in parts], [p[1] for p in parts]
    everything = np.concatenate(tr + va)
    assert len(everything) == len(set(everything.tolist())) == len(y), "each image exactly once"
    frac = [round(float((y[v] % 2).mean()), 3) for v in va]
    print(n, "train per task", [len(v) for v in tr], "validation per task", [len(v) for v in va], "second-class share in validation", frac)
    a.bar(np.arange(5) - .2, [len(v) for v in tr], .4, label="training", color="#4269d0"); a.bar(np.arange(5) + .2, [len(v) for v in va], .4, label="validation", color="#efb118")
    a.set_xticks(range(5), [f"task {t + 1}" for t in range(5)]); a.set_title(n); a.set_ylabel("images"); a.legend()
guard.fig(4, "splits", fig, "Training and validation images per task after holding back 10% of the official training file. Every image lands in exactly one part, so tuning never sees training or official held-out images.", STATE)
