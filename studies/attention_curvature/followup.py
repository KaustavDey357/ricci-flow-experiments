"""Added AFTER seeing the main result (exploratory): does curvature still add something once simpler, transport-free
attention quantities are controlled, and do DeiT networks with random weights show the same number?
Uses the saved curvatures; only the states are recomputed."""
import sys, glob, numpy as np, torch
from models import *; from attention_curvature import *; from flow_stats import gap, boot
torch.set_num_threads(1)
for name in sys.argv[1:]:
    vis = "deit" in name; M = load(name)
    if vis: X, _ = images("test", 3); o = np.random.default_rng(1).permutation(len(X))[:30]; inp = [dict(pixel_values=X[i:i + 1]) for i in o]
    else: inp = [dict(input_ids=torch.tensor(w[None])) for w in windows(name, "test", 30)]
    R = []
    for t, x in enumerate(inp):
        z = np.load(f"results/flow/{name}/test_{t:03d}.npz"); P = z["pairs"].astype(int); I, J = P.T; _, H, A = states(M, x); A = A.mean(1); g = gap(P, vis); r = []
        for l in range(len(A)):
            d = z["d"][l].astype(float); assert np.allclose(d, np.linalg.norm(H[l][I] - H[l][J], axis=1), rtol=1e-3)
            y = np.log(z["d"][l + 1] / d); k = z["kap"][l].mean(0); B = A[l] @ H[l]; b = z["bar"][l].mean(0)
            step = [np.linalg.norm((H[l] + a * B)[I] - (H[l] + a * B)[J], axis=1) for a in (.5, 2)]
            move = np.linalg.norm(H[l + 1] - H[l], axis=1); link = A[l][I, J] + A[l][J, I]; over = np.minimum(A[l][I], A[l][J]).sum(1)
            base = [d, g, b]
            r.append([partial_spearman(k, y, c) for c in (base, base + step, base + [link], base + [over], base + [move[I] + move[J]], base + step + [link, over, move[I] + move[J]])])
        R.append(np.mean(r, 0))
    print(name, *[f"{n} {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}];" for n, b in zip(("primary", "+averaging step", "+direct attention", "+shared attention", "+step size", "+all"), map(boot, np.array(R).T))], flush=True)
