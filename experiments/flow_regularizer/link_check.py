"""What does curvature add beyond link length? Saved final networks, validation images, no training."""
import sys, numpy as np, torch, torch.nn.functional as F
from data import load_cifar, split
from flow_reg import knn_links, approx_ollivier
from model import ResNet18
from train import MEAN, STD
torch.set_num_threads(2)
X, y = load_cifar("cifar10", sys.argv[1], "train"); _, va = split(y); va = np.random.default_rng(0).permutation(va)[:1024]
x = (torch.from_numpy(X[va]).float() / 255 - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[None, :, None, None]; y = torch.from_numpy(y[va])
auc = lambda s, t: ((torch.argsort(torch.argsort(s)).double() + 1)[t].sum() - t.sum() * (t.sum() + 1) / 2).item() / (t.sum().item() * (~t).sum().item())
rank = lambda v: torch.argsort(torch.argsort(v)).double()
for st in ("small10", "noise40"):
    for arm in ("ce", "ricci"):
        rows = []
        for s in (0, 1, 2):
            m = ResNet18(); m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(f"results/final/{st}/{arm}/seed{s}.pt").items()}); m.eval()
            with torch.no_grad():
                fs = [m(b, features=True)[1][4:7] for b in x.split(256)]
            for l in range(3):
                K, D, S = [], [], []
                for b, f in enumerate(fs):
                    h, t = f[l], y[b * 256:(b + 1) * 256]; a = knn_links(h, 10); i, j = torch.triu(a, 1).nonzero(as_tuple=True)
                    d = (h[i] - h[j]).norm(dim=1); K.append(approx_ollivier(a)[i, j]); D.append(d / d.mean()); S.append(t[i] == t[j])
                K, D, S = map(torch.cat, (K, D, S))
                # curvature with the part explained by length (20 equal length bins) removed
                q = (rank(D) * 20 / len(D)).long().clamp(max=19); r = K - torch.stack([K[q == c].mean() for c in range(20)])[q]
                rows.append([l, torch.corrcoef(torch.stack([rank(K), rank(D)]))[0, 1].item(), 1 - (r.var() / K.var()).item(), S.float().mean().item(), auc(K, S), auc(-D, S), auc(r, S)])
        r = np.array(rows)
        for l in range(3):
            print(st, arm, f"block {l+5}: rank corr curvature-length %.2f | variance of curvature explained by length %.2f | same-class share %.2f | finds same-class links (0.5 = chance): curvature %.2f, shortness %.2f, curvature beyond length %.2f" % tuple(r[r[:, 0] == l][:, 1:].mean(0)))
