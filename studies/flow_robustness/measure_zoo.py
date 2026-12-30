"""Part A: flow profile and clean accuracy of every public model on two disjoint draws of 1,000 official images.
Resumable: one json per model. Usage: measure_zoo.py [names...]; waits for downloads that are still running."""
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np, torch
from gram_flow import gram, step
from zoo import DIR, Zoo
from zoo_list import ZOO
torch.set_num_threads(2)
OUT = Path(__file__).parent / "results" / "zoo"; OUT.mkdir(parents=True, exist_ok=True)
N = 1000


def images():
    d = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/cifar-10-batches-py/test_batch"), "rb"), encoding="latin1")
    y = np.array(d["labels"]); rng = np.random.default_rng(0)
    cls = [rng.permutation(np.where(y == c)[0]) for c in range(10)]
    for r in range(2):
        ix = np.sort(np.concatenate([c[r * N // 10:(r + 1) * N // 10] for c in cls]))
        yield r, ix, torch.tensor(d["data"][ix] / 255.0, dtype=torch.float32).view(-1, 3, 32, 32), torch.tensor(y[ix])


@torch.no_grad()
def grams(net, x):
    out = [gram(x)]; h = x
    for f in net.stages():
        h = torch.cat([f(b) for b in h.split(50)]); out.append(gram(h))
    return out, net.fc(h)


def run(name):
    t0 = time.time(); net = Zoo(name); rows, acc = [], []
    for r, ix, x, y in images():
        t = time.time(); saved = OUT / f"{name}_draw{r}_grams.npz"
        if saved.exists():
            z = np.load(saved); G, logits = list(torch.tensor(z["G"]).double()), torch.tensor(z["logits"])
        else:
            G, logits = grams(net, x)
            np.savez_compressed(saved, G=torch.stack(G).float().numpy(), logits=logits.numpy(), ix=ix)
        tf = time.time() - t
        acc.append(float((logits.argmax(1) == y).float().mean()))
        for k in (50, 20):
            for l in range(len(G) - 1):
                rows.append(dict(draw=r, k=k, kind="approx_orc", layer=l + 1, **step(G[l], G[l + 1], k, y=y)))
        for l in range(len(G) - 1):
            rows.append(dict(draw=r, k=50, kind="aug_forman", layer=l + 1, **step(G[l], G[l + 1], 50, kind="aug_forman", null=False)))
    json.dump(dict(name=name, clean=acc, mismatch=net.mismatch, forward_s=tf, total_s=time.time() - t0, rows=rows), open(OUT / f"{name}.tmp", "w"))
    (OUT / f"{name}.tmp").rename(OUT / f"{name}.json")
    ex = np.mean([r["unique_excess"] for r in rows if r["k"] == 50 and r["kind"] == "approx_orc"])
    print(f"{name}: clean {np.mean(acc):.3f} flow {ex:+.3f} mismatch {net.mismatch} forward {tf:.0f}s total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or [a for p in zip(list(ZOO)[:16], list(ZOO)[16:]) for a in p]
    while names:
        left = []
        for n in names:
            if (OUT / f"{n}.json").exists():
                continue
            if not (DIR / f"{n}.pt").exists():
                left.append(n); continue
            try:
                run(n)
            except Exception as e:
                print("FAILED", n, type(e).__name__, str(e)[:300], flush=True)
        if len(left) == len(names):
            time.sleep(60)
        names = left
    print("ZOO FINISHED", flush=True)
