"""Why does the bare Ricci step (not) denoise? One fixed small step, sign and density of curvature."""
import re, torch, numpy as np
torch.set_num_threads(1)
src = open("check_layer.py").read().split("# 1. matches")[0]; exec(src)
torch.manual_seed(5)
for shape in GEN:
    c = torch.stack([GEN[shape](1024) for _ in range(4)]); r = torch.stack([GEN[shape](2048) for _ in range(4)])
    for sig in (.01, .03):
        n = c + sig*torch.randn_like(c); b, s = chamfer(n, r).mean(), SD[shape](n).mean()
        W, K, A = edge_weights(n, 16, "ricci"); e = A > 0
        nn = torch.cdist(n, n).topk(17, largest=False).values[..., 1:].mean(-1)
        node = K.sum(-1)/A.sum(-1); off = SD[shape](n)
        d = torch.cdist(n, n)
        line = [f"{shape} {sig}: mean K {K[e].mean():.3f}, positive {100*(K[e]>0).float().mean():.0f}%",
                f"corr(K, edge length) {np.corrcoef(K[e], d[e])[0,1]:.2f}", f"corr(node K, distance off surface) {np.corrcoef(node.flatten(), off.flatten())[0,1]:.2f}"]
        for eta in (.5, 1.):
            for arm in ("ricci", "uniform", "flipped", "shuffled"):
                w, _, _ = edge_weights(n, 16, arm); p = n + eta*flow_displacement(n, w)
                line.append(f"eta{eta} {arm}: CD {100*(chamfer(p, r).mean()/b-1):+.1f}% surf {100*(SD[shape](p).mean()/s-1):+.1f}%")
        print("; ".join(line), flush=True)
