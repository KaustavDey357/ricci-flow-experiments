"""Does the Gram version equal the Idea 1 code, and does the measure see planted changes but not smoothing or noise?"""
import torch
import flow_metrics as fm
import gram_flow as gf
torch.set_num_threads(2); torch.manual_seed(0)
import os, pickle, numpy as np
d = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/cifar-10-batches-py/data_batch_1"), "rb"), encoding="latin1")
h = torch.tensor(d["data"][:600] / 255.0, dtype=torch.float32)
h = torch.relu(h @ torch.randn(3072, 512) / 50); k = 30
A = fm.knn_graph(h, k); K = fm.edge_curvature(A); K = K / K[A > 0].abs().mean()
move = lambda W, e: h + e * ((W @ h - W.sum(1, keepdim=True) * h) / A.sum(1, keepdim=True))
cases = {"flow": move(K, .1), "reversed": move(-K, .1), "smoothing": fm.smooth(h, A, .1), "noise": fm.matched_noise(h, A, .8, k, 99)}
for n, b in cases.items():
    g = gf.step(gf.gram(h), gf.gram(b), k); f = fm.step_test(h, b, k)
    print(f"{n:10s} kept {g['kept']:.2f} | beyond_excess gram {g['beyond_excess']:+.3f} original {f['beyond_excess']:+.3f} | hop_excess {g['hop_excess']:+.3f} {f['hop_excess']:+.3f} | raw diff {max(abs(g[m]-f[m]) for m in ('hop','link','beyond')):.1e}")
