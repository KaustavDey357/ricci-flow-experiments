"""Exploratory, after the main result: the random-noise null itself scores negative in trained language models.
Is that because tokens differ in how far they move? Controls the move size of both tokens, in the real update and in the null."""
import sys, numpy as np, torch
from models import *; from attention_curvature import *; from flow_stats import gap, boot
torch.set_num_threads(1)
for name in sys.argv[1:]:
    vis = "deit" in name; M = load(name); R = []
    if vis: X, _ = images("test", 3); o = np.random.default_rng(1).permutation(len(X))[:30]; inp = [dict(pixel_values=X[i:i + 1]) for i in o]
    else: inp = [dict(input_ids=torch.tensor(w[None])) for w in windows(name, "test", 30)]
    for t, x in enumerate(inp):
        z = np.load(f"results/flow/{name}/test_{t:03d}.npz"); P = z["pairs"].astype(int); I, J = P.T; H = states(M, x)[1]; g = gap(P, vis); r = []
        for l in range(len(H) - 1):
            d = z["d"][l].astype(float); k = z["kap"][l].mean(0); m = np.linalg.norm(H[l + 1] - H[l], axis=1); f = lambda a, b: np.sqrt(a ** 2 + b ** 2 + d ** 2)
            c = [d, g, z["bar"][l].mean(0), np.maximum(m[I], m[J]), np.minimum(m[I], m[J]), f(m[I], m[J]) / d]      # last: expected growth under pure noise
            yr = np.log(z["d"][l + 1] / d); yn = [np.log(q / d) for q in z["dnoise"][l]]
            a, b, s = partial_spearman(k, yr, c), np.mean([partial_spearman(k, q, c) for q in yn]), partial_spearman(z["shuf"][l].mean(0), yr, c[:2] + [z["bshuf"][l].mean(0)] + c[3:])
            r.append([a, b, a - b, s, a - s])
        R.append(np.nanmean(r, 0))
    print("RESULT", name, *[f"{n} {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}];" for n, b in zip(("real", "noise", "real-noise", "shuffled", "real-shuffled"), map(boot, np.array(R).T))], flush=True)
