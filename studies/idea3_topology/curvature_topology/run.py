"""Train one network per job, measure it before and after training, save results/<tag>/<job>.pkl. Finished jobs are skipped.

python curvature_topology/run.py pilot | main   [worker n_workers]"""
import os, pickle, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parents[1])]
from curvature_topology import data
from curvature_topology.score import measure
from neural_networks import DNN

STEPS, BATCH, LR = 3000, 128, 1e-3
SIZES = [(8, 25), (4, 25), (16, 25), (8, 100)]  # depth, width


def jobs(mode):
    if mode == "pilot":
        return [(n, 8, 25, 900, "true") for n in data.NAMES]
    out = [(n, d, w, s, "true") for (d, w) in SIZES for s in (0, 1, 2) for n in data.NAMES]
    out += [(n, 8, 25, s, "random") for s in (0, 1, 2) for n in data.NAMES]
    return out


def accuracy(net, X, y):
    with torch.no_grad():
        return float(((net(X).squeeze(1) > 0) == (y > .5)).float().mean())


def run(name, depth, width, seed, labels):
    Xtr, ytr, Xva, yva = data.load(name, seed)
    if labels == "random":
        ytr = np.random.default_rng(seed + 77).permutation(ytr)
    Xtr, Xv = torch.tensor(Xtr), torch.tensor(Xva)
    t, tv = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    torch.manual_seed(seed)
    net = DNN(Xtr.shape[1], width, depth)
    feats = lambda: [np.asarray(f) for f in net.features(Xv)[:-1]]  # input and hidden layers, not the output
    before = feats()
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(seed)
    start = time.time()
    for step in range(STEPS):
        ix = torch.randint(len(Xtr), (BATCH,), generator=gen)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xtr[ix]).squeeze(1), t[ix])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    trained = time.time() - start
    after = feats()
    out = {"job": (name, depth, width, seed, labels), "train_acc": accuracy(net, Xtr, t), "val_acc": accuracy(net, Xv, tv),
           "before": measure(before, yva, 25), "after": measure(after, yva, 25),
           "hidden": [f.astype(np.float32) for f in after[1:]]}
    order = np.random.default_rng(seed + 5).permutation(np.arange(1, depth + 1))
    out["shuffled"] = measure([after[0]] + [after[q] for q in order], yva, 25, with_loops=False, horizons=(1,))
    if (depth, width, labels) == (8, 25, "true"):
        for k in (10, 50):
            out[f"after_k{k}"] = measure(after, yva, k)
    out["seconds"] = (trained, time.time() - start)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    w, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 2 else (0, 1)
    torch.set_num_threads(int(os.environ.get("IDEA3_THREADS", 1)))
    folder = ROOT / "results" / mode; folder.mkdir(parents=True, exist_ok=True)
    for j in jobs(mode)[w::n]:
        f = folder / ("_".join(map(str, j)) + ".pkl")
        if f.exists():
            continue
        r = run(*j)
        tmp = f.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(r)); tmp.replace(f)
        tr = [q for q in r["after"][1] if q["horizon"] == 1]
        print(*j, f"train {r['train_acc']:.3f} val {r['val_acc']:.3f} cut {[q['cut'] for q in tr]}",
              f"dup {max(q['duplicates'] for q in r['after'][0]):.2f} {r['seconds'][0]:.0f}+{r['seconds'][1]-r['seconds'][0]:.0f}s", flush=True)
