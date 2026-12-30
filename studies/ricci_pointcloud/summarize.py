"""Validation summary: Chamfer per arm, and paired per-seed differences (ricci minus each other arm)."""
import json, os, numpy as np
A = ("none", "ricci", "uniform", "shuffled", "flipped", "random"); F = "results/final/{}_{}_seed{}.json"
for t, main in (("denoise", ("0.01", "0.02", "0.03")), ("complete", ("0.25", "0.5"))):
    R = {a: [json.load(open(F.format(t, a, s))) for s in range(3) if os.path.exists(F.format(t, a, s))] for a in A}
    print(f"\n{t}: Chamfer x1000 on validation shapes, mean of seeds")
    for a in A:
        if not R[a]: continue
        lv = {l: np.mean([np.mean(r["val"][l]["cd"]) for r in R[a]])*1e3 for l in R[a][0]["val"]}
        ex = {k: np.mean([np.mean([np.mean(r["val"][l][k]) for l in main]) for r in R[a]]) for k in ("to_shape", "spacing")}
        print(f"  {a:9s} n={len(R[a])}", {l: round(v, 2) for l, v in lv.items()}, f"to_shape {ex['to_shape']*1e3:.2f} spacing {ex['spacing']:.3f}", "eta", [np.round(r["eta"], 2).tolist() for r in R[a]], f"{np.mean([r['seconds'] for r in R[a]]):.0f}s")
    m = {a: {r["config"]["seed"]: np.mean([np.mean(r["val"][l]["cd"]) for l in main]) for r in R[a]} for a in A}
    for b in A:
        s = sorted(set(m["ricci"]) & set(m[b]))
        if b != "ricci" and s: print(f"  ricci vs {b:9s}", "Chamfer change % per seed:", [round(100*(m["ricci"][i]/m[b][i]-1), 2) for i in s])
