"""Quick look at one finished run: python show.py path/to/done.json"""
import json, sys
import pandas as pd
r = json.load(open(sys.argv[1])); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(r["args"], "probe", r["probe_acc"], "measure s", r.get("measure_seconds"), "train s", r["train_seconds"])
for part in ("val", "train"):
    s = pd.DataFrame(r["steps_" + part]); l = pd.DataFrame(r["layers_" + part])
    print(part, "\n", s[s.k == 50][["pool", "step", "kept", "hop", "hop_excess", "link_excess", "unique", "unique_null", "unique_excess", "unique_shuffled"]].round(3).to_string(index=False))
    q = l[(l.k == 50) & (l.pool == "gap")]; print(q[["layer", "curv_mean", "curv_sd", "sphere_sd", "same_class", "nc1", "within_over_between", "eff_dim", "top1_var", "uniformity"]].round(3).to_string(index=False))
    print("main score by k:", s[(s.pool == "gap") & (s.step >= 1)].groupby("k").unique_excess.mean().round(3).to_dict())
