"""Best tuning setting for one task and arm, by validation Chamfer averaged over the trained levels."""
import glob, json, sys, numpy as np
def score(f):
    r = json.load(open(f)); return np.mean([np.mean(v["cd"]) for k, v in r["val"].items() if k != "0.05"]), r["config"]
s, c = min((score(f) for f in glob.glob(f"results/tune/{sys.argv[1]}_{sys.argv[2]}_*.json")), key=lambda t: (np.nan_to_num(t[0], nan=9.)))
print("--lr", c["lr"], "--eta0", c["eta0"])
