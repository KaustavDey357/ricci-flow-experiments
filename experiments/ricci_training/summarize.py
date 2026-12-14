"""Summarise results/ricci_training into a markdown table (mean ± std over seeds)."""
import collections, glob, json, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "ricci_training")
DATASETS = ["circles", "4circles", "cylinders", "tori", "mnist17"]

D = collections.defaultdict(list)
for f in glob.glob(os.path.join(RES, "*", "*", "seed*.json")):
    ds, tag = f.split(os.sep)[-3:-1]
    D[(ds, tag)].append(json.load(open(f)))


def ms(v):
    v = [x for x in v if x is not None]
    return f"{np.mean(v):.1f} ± {np.std(v):.1f}" if v else "–"


def arm_name(tag):
    if tag.startswith("random"): return "random net (untrained)"
    if tag.startswith("ce_"): return "CE (paper, to 99% train)"
    if tag.startswith("ricciL"): return "Ricci, label-informed curvature"
    if tag.startswith("ricci_"): return "Ricci only (no labels)"
    if tag.startswith("ceR_lam0.0_"): return "CE 1000 steps"
    if tag.startswith("ceR_lam0.1"): return "CE + 0.1·Ricci"
    if tag.startswith("ceR_lam1.0_"): return "CE + 1·Ricci"
    return tag


ORDER = ["random", "ce_", "ricci_", "ricciL", "ceR_lam0.0_", "ceR_lam0.1", "ceR_lam1.0_"]
lines = []
for ds in DATASETS:
    rows = [(t, rs) for (d, t), rs in D.items() if d == ds]
    rows.sort(key=lambda x: next(i for i, o in enumerate(ORDER) if x[0].startswith(o)))
    raw = rows[0][1][0]["probe_acc_per_layer"][0] if rows else None
    lines.append(f"\n### {ds}  (linear probe on raw input: {raw:.1f}%)\n")
    lines.append("| arm | seeds | probe acc (last hidden) | kNN acc | head acc | Euclid. flow corr (mean over layers) | paper layer-Ricci coef (mean) | curvature gap (last) | modularity (last) | eff. rank |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for t, rs in rows:
        fc = [np.mean(r["flow_corr_per_layer"]) for r in rs]
        rc = [np.nanmean(r["layer_ricci_coef"]) if r.get("layer_ricci_coef") else None for r in rs]
        gap = [r["curvature_gap"][-1] if r.get("curvature_gap") else None for r in rs]
        mod = [r["modularity"][-1] if r.get("modularity") else None for r in rs]
        lines.append(f"| {arm_name(t)} | {len(rs)} | {ms([r['probe_acc_last'] for r in rs])} | "
                     f"{ms([r['knn_acc_last'] for r in rs])} | {ms([r['head_acc'] for r in rs])} | "
                     f"{np.mean(fc):.2f} | {ms(rc) if any(x is not None for x in rc) else '–'} | "
                     f"{ms(gap)} | {ms(mod)} | {np.mean([r['eff_rank_last'] for r in rs]):.2f} |")
out = "\n".join(lines)
print(out)
if len(sys.argv) > 1:
    open(sys.argv[1], "w").write(out)
