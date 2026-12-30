"""Progress table over the finished final runs (validation images)."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent / "results" / "final"
for ds in ("mnist", "fmnist", "cifar10"):
    for d in sorted((R / ds).glob("*")):
        rs = [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))]
        if not rs: continue
        dr, co, ck, hd, prb = [], [], [], [], []
        for r in rs:
            V, P = np.array(r["val_acc"]), np.array(r["probe_acc"])
            hd.append([V[t + 1, t] - V[-1, t] for t in range(4)]); prb.append([P[t + 1, t] - P[-1, t] for t in range(4)])
            f = {(q["stage"], q["task"]): q for q in r["flow"]}
            for t in range(1, 5):
                e, s = f[(5, t)], f[(t, t)]
                dr.append(np.nanmean([np.nanmean(e["k50"]["drift"]["eta"]), np.nanmean(e["k50"]["drift"]["approx_orc"][1:])]))
                co.append(np.nanmean(np.abs(np.array(e["k50"]["coef"]["approx_orc"], float) - np.array(s["k50"]["coef"]["approx_orc"], float))))
                ck.append(np.nanmean(e["cka"][1:]))
        print(f"{ds:8}{d.name:14} n={len(rs)} acc {np.mean([r['avg_acc'] for r in rs]):5.1f} forget {np.mean(hd):5.1f} probe-forget {np.mean(prb):5.1f} | flow drift {np.mean(dr):.2f} |dcoef| {np.mean(co):.3f} CKA {np.mean(ck):.2f} | sec {np.mean([r['seconds'] for r in rs]):.0f} flow {np.mean([r['seconds_flow'] for r in rs]):.0f}")
