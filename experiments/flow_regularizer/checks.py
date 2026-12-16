"""Checks that need no training, plus a speed test on random images (weights are never updated)."""
import sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "../..")
from flow_reg import knn_links, approx_ollivier, step_loss, flow_loss
from model import ResNet18
torch.manual_seed(0); torch.set_num_threads(2)
h = torch.randn(200, 16)
a = knn_links(h, 10)
try:
    from ricci_curvatures import Ricci_Curvature_Calculator as R
    A = a.numpy(); ref = R(A).approx_ollivier_ricci(); ref = np.asarray(ref.todense() if hasattr(ref, "todense") else ref)
    print("max curvature difference from the repo's code on links:", float(np.abs((ref - approx_ollivier(a).numpy()) * A).max()))
except Exception as e:
    print("repo comparison not run:", repr(e))
# a map that performs the step exactly has loss 0; scale does not matter
x = torch.randn(120, 8)
print("keep, identical features:", float(step_loss(x, 7 * x, 10, .5, "keep")[0]), "(expect 0)")
# following the target raises the flow: optimise free coordinates, no network and no data
for kind in ("ricci", "anti", "random", "keep"):
    z = (x + 0).clone().requires_grad_(); o = torch.optim.SGD([z], lr=5.0); g = torch.Generator()
    for _ in range(300):
        g.manual_seed(0); l, s = step_loss(x, z, 10, .5, kind, g); o.zero_grad(); l.backward(); o.step()
    print(f"{kind:7s} loss {float(l):.4f}  stretch-curvature correlation {float(s['corr']):+.2f}")
if torch.cuda.is_available():
    for w in (64, 32):
        m = ResNet18(10, w).cuda().to(memory_format=torch.channels_last); X = torch.randn(256, 3, 32, 32, device="cuda").to(memory_format=torch.channels_last); Y = torch.randint(0, 10, (256,), device="cuda")
        for name, every in (("plain", 0), ("flow every step", 1), ("flow every 4th", 4)):
            torch.cuda.reset_peak_memory_stats()
            for it in range(50):
                if it == 10: torch.cuda.synchronize(); t = time.time()
                use = every and it % every == 0
                with torch.autocast("cuda", torch.float16):
                    o = m(X, features=bool(use)); o, fe = o if use else (o, None); L = F.cross_entropy(o, Y)
                if use: L = L + flow_loss(fe[4:], 10, .5)[0]
                m.zero_grad(); L.backward()
            torch.cuda.synchronize(); s = (time.time() - t) / 40
            print(f"width {w} {name}: {s*1000:.0f} ms/step, {s*176:.1f} s per full epoch, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
