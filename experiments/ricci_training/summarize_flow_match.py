"""Students copying a teacher's flow: mean over seeds (and every seed) per dataset and arm."""
import glob, json, os, sys, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "flow_match")
DS = ["circles", "4circles", "cylinders", "tori", "mnist17"]
ARMS = ["edge_ce", "edge0_ce", "dist_ce", "curv_ce", "both_ce", "shuf_ce", "curvshuf_ce", "edge_rand", "edge0_rand", "curv_rand"]
for ds in DS:
    B = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/{ds}/baseline_seed*.json"))]
    print(f"\n## {ds}")
    rows = [("teacher", [b["teacher"] for b in B]), ("student at init", [b["student_init"] for b in B])]
    rows += [(a, [json.load(open(f)) for f in sorted(glob.glob(f"{R}/{ds}/{a}_seed*.json"))]) for a in ARMS]
    for a, rs in rows:
        if rs:
            g = lambda k: f"{np.mean([r[k] for r in rs]):5.1f} {np.round([r[k] for r in rs]).astype(int).tolist()}"
            fc = lambda k: f"{np.mean([r[k] for r in rs]):.2f}"
            print(f"{a:16s} probe {g('probe')} | 10 labels {g('probe_10labels')} | cluster {g('cluster')} | agree {g('agree_teacher')} | corr curv {fc('flow_corr_curv')} edge {fc('flow_corr_edge')} | loss {np.mean([r['loss'][-1][1] for r in rs if 'loss' in r] or [np.nan]):.2f}")
