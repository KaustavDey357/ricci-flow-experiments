"""Steps 4-6: pick the subset with no shape shared (by id or near-identical geometry) across splits."""
import json, sys, zipfile
import numpy as np, pandas as pd, torch
torch.set_num_threads(2); rng = np.random.default_rng(0)
df = pd.read_csv("data/manifest.csv", dtype={"shape_id": str}); raw = np.load("data/raw_cache.npz")
CATS = {"airplane": "02691156", "car": "02958343", "chair": "03001627", "lamp": "03636649", "table": "04379243"}
root = "shapenetcore_partanno_segmentation_benchmark_v0_normal/"; Z = zipfile.ZipFile("data/download/shapenet_hf.zip")
lists = {s: {tuple(p.split("/")[1:]) for p in json.loads(Z.read(f"{root}train_test_split/shuffled_{s}_file_list.json"))} for s in ("train", "val", "test")}
multi = {k for a, b in (("train", "val"), ("train", "test"), ("val", "test")) for k in lists[a] & lists[b]}
df["cat_id"] = df.category.map(CATS); df["multi"] = [(c, i) in multi for c, i in zip(df.cat_id, df.shape_id)]
df["id_twice"] = df.shape_id.duplicated(keep=False)
print("listed in several splits, our 5 categories:", df.multi.groupby(df.category).sum().to_dict())
n0 = len(df); small = df.n_unique < 2048
df = df[~small & ~df.multi & ~df.id_twice]; print(f"cleaning: {n0} -> {len(df)} (under 2048 points {small.sum()})")
def fps(p, n):
    p = torch.from_numpy(p); out = torch.zeros(n, dtype=torch.long); d = torch.full((len(p),), 1e9); i = 0
    for t in range(n): out[t] = i; d = torch.minimum(d, ((p-p[i])**2).sum(-1)); i = int(d.argmax())
    return out.numpy()
def norm(a):
    p = a[:, :3]; c = (p.max(0)+p.min(0))/2; return (p-c)/np.linalg.norm(p-c, axis=1).max()
def cd(a, b): d = torch.cdist(a, b); return (d.min(2).values.mean(1)+d.min(1).values.mean(1))/2
out, info = {}, []
for cat, cid in CATS.items():
    P, ids, sp = [], [], []
    for s, n in (("test", 150), ("val", 100), ("train", 750)):
        g = df[(df.category == cat) & (df.split == s)].sort_values("shape_id"); g = g.sample(min(n, len(g)), random_state=0)
        for i in g.shape_id: P.append(norm(raw[f"{cid}/{i}"])); ids.append(i); sp.append(s)
    sp = np.array(sp); S = torch.stack([torch.from_numpy(p[rng.permutation(len(p))[:256]]) for p in P]).float()
    B = torch.stack([torch.from_numpy(p[rng.permutation(len(p))[:1024]]) for p in P]).float()
    self_cd = torch.cat([cd(torch.from_numpy(p[rng.permutation(len(p))[:1024]])[None].float(), B[i:i+1]) for i, p in enumerate(P)])
    thr = float(torch.quantile(self_cd, .95))*1.25; drop = np.zeros(len(P), bool); near = []
    for lower, upper in (("test", ("val", "train")), ("val", ("train",))):
        for i in np.where((sp == lower) & ~drop)[0]:
            J = np.where(np.isin(sp, upper) & ~drop)[0]; d = torch.cat([cd(S[i:i+1].expand(len(j), -1, -1), S[j]) for j in np.array_split(J, max(1, len(J)//200))])
            top = J[d.topk(min(5, len(J)), largest=False).indices.numpy()]; e = cd(B[i:i+1].expand(len(top), -1, -1), B[top]).numpy()
            near.append(e.min()); drop[top[e < thr]] = True
    for s, n in (("test", 150), ("val", 100), ("train", 600)):
        keep = np.where((sp == s) & ~drop)[0][:n]
        info += [dict(category=cat, split=s, shape_id=ids[i]) for i in keep]
        for i in keep: out.setdefault(s, []).append(P[i][fps(P[i].astype(np.float32), 2048)].astype(np.float32))
    print(f"{cat}: same-shape resampling distance {self_cd.median():.4f}, cut {thr:.4f}, near-copies dropped {drop.sum()}, kept "
          + ", ".join(f"{s} {min(n, ((sp==s)&~drop).sum())}" for s, n in (('train', 600), ('val', 100), ('test', 150)))
          + f", closest remaining pair median {np.median(near):.4f}", flush=True)
m = pd.DataFrame(info); m.to_csv("data/subset.csv", index=False)
assert not m.shape_id.duplicated().any()
np.savez("data/subset.npz", **{s: np.stack(v) for s, v in out.items()})
print({s: np.stack(v).shape for s, v in out.items()})
