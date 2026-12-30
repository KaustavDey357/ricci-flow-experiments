"""Steps 1-2: read the raw zip (never modified), keep 5 categories, report quality, save manifest and raw cache."""
import io, json, os, sys, zipfile
import numpy as np, pandas as pd
CATS = {"02691156": "airplane", "02958343": "car", "03001627": "chair", "03636649": "lamp", "04379243": "table"}
Z = zipfile.ZipFile(sys.argv[1]); root = "shapenetcore_partanno_segmentation_benchmark_v0_normal/"
split = {}
for s in ("train", "val", "test"):
    for p in json.loads(Z.read(f"{root}train_test_split/shuffled_{s}_file_list.json")):
        split.setdefault(tuple(p.split("/")[1:]), []).append(s)
names = set(Z.namelist()); rows, clouds = [], {}
print("shapes listed in more than one split:", sum(len(v) > 1 for v in split.values()), "| listed but missing from the file:", sum(f"{root}{c}/{i}.txt" not in names for c, i in split))
for (c, i), s in sorted(split.items()):
    if c not in CATS or f"{root}{c}/{i}.txt" not in names: continue
    a = np.array(Z.read(f"{root}{c}/{i}.txt").split(), dtype=np.float32).reshape(-1, 7)
    p = a[:, :3]; u = len(np.unique(p, axis=0)); ext = np.ptp(p, axis=0)
    rows.append(dict(shape_id=i, category=CATS[c], split=s[0], n_points=len(p), n_unique=u, bad_values=int((~np.isfinite(a)).sum()),
                     radius=float(np.linalg.norm(p-(p.max(0)+p.min(0))/2, axis=1).max()), ext_x=ext[0], ext_y=ext[1], ext_z=ext[2], flatness=float(ext.min()/ext.max())))
    clouds[f"{c}/{i}"] = a[:, :6]
df = pd.DataFrame(rows); df.to_csv("data/manifest.csv", index=False)
np.savez("data/raw_cache.npz", **clouds)
print(pd.crosstab(df.category, df.split)); print(df.describe().T.to_string())
print("ids in two categories:", df.shape_id.duplicated().sum(), "| shapes under 2048 unique points:", df.assign(s=df.n_unique < 2048).groupby("category").s.sum().to_dict())
