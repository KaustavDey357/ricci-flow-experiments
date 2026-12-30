"""Neural-collapse link: for each class, is the layer step where it tightens most also the step where its curvature rises most / evens out most?"""
import json, os, numpy as np
from pathlib import Path
R = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../runs/objective_flows/final"))
for s in ["untrained", "ce", "reg", "simclr", "vicreg", "ae", "ce_randlab"]:
    up = ev = n = 0; steps = []
    for f in R.glob(f"{s}/seed*/done.json"):
        L = sorted((l for l in json.loads(f.read_text())["layers_val"] if l["pool"] == "gap" and l["k"] == 50 and l["layer"] >= 1), key=lambda l: l["layer"])
        t, m, d = (np.array([l[c] for l in L], float) for c in ("class_tightness", "curv_class_mean", "curv_class_sd"))
        i = np.diff(np.log(t), axis=0).argmin(0); up += (np.diff(m, axis=0).argmax(0) == i).sum(); ev += (np.diff(d, axis=0).argmin(0) == i).sum(); n += len(i); steps += (i+1).tolist()
    print(f"{s:11s} classes x seeds {n}: curvature rises most at same block {up}, evens out most at same block {ev} (chance about {n/8:.0f}); tightening block counts {np.bincount(steps, minlength=9)[1:].tolist()}; last-layer within-class curvature spread {d[-1].mean():.3f}, mean {m[-1].mean():.3f}")
