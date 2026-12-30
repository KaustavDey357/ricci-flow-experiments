"""Tables over all finished final networks. Main score fixed before training: mean unique_excess over steps 1-8 (stem -> block 8),
channel means, k=50, validation probes."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/objective_flows/final")); rows, per = [], []
for f in sorted(R.glob("*/seed*/done.json")):
    r = json.loads(f.read_text())
    if "failed" in r: print("FAILED", f, r["failed"]); continue
    for part in ("val", "train"):
        s, l = pd.DataFrame(r["steps_" + part]), pd.DataFrame(r["layers_" + part])
        g = s[(s.pool == "gap") & (s.step >= 1)]; m = g[g.k == 50]; L = l[(l.pool == "gap") & (l.k == 50)].set_index("layer")
        row = dict(setting=r["args"]["setting"], seed=r["args"]["seed"], part=part, probe=r["probe_acc"], main=m.unique_excess.mean(),
                   k20=g[g.k == 20].unique_excess.mean(), k100=g[g.k == 100].unique_excess.mean(), shuffled=m.unique_shuffled.mean(),
                   flat=s[(s.pool == "flat") & (s.step >= 1)].unique_excess.mean(), link=m.link_excess.mean(), paper=m.hop.mean(), paper_excess=m.hop_excess.mean(),
                   sd_first=L.curv_sd[1], sd_last=L.curv_sd[9], sd_slope=np.polyfit(range(1, 10), L.curv_sd[1:10], 1)[0], sphere_last=L.sphere_sd[9],
                   eff_dim=L.eff_dim[9], top1=L.top1_var[9], nc1=L.nc1[9], tight=L.within_over_between[9], unif=L.uniformity[9])
        rows.append(row)
        for q in m.itertuples(): per.append(dict(setting=row["setting"], seed=row["seed"], part=part, step=q.step, unique=q.unique_excess, hop=q.hop_excess, link=q.link_excess, sd=L.curv_sd[q.step + 1]))
T, P = pd.DataFrame(rows), pd.DataFrame(per)
out = Path(__file__).resolve().parent / "ml_pipeline"; T.to_csv(out / "final_scores.csv", index=False); P.to_csv(out / "final_steps.csv", index=False)
order = ["untrained", "ce", "ce_randlab", "simclr", "simclr_randpair", "vicreg", "ae", "reg", "mix25", "mix50", "mix75"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for part in sys.argv[1:] or ["val"]:
    t = T[T.part == part]; print(part, "networks:", t.groupby("setting").size().reindex(order).to_dict())
    print(t.groupby("setting").mean(numeric_only=True).drop(columns="seed").reindex(order).round(3).to_string())
    print("main score per seed\n", t.pivot(index="setting", columns="seed", values="main").reindex(order).round(3).to_string())
    print("by step\n", P[P.part == part].pivot_table(index="setting", columns="step", values="unique").reindex(order).round(2).to_string())
