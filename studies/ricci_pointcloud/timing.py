"""Cost of one forward+backward pass per arm on random input (nothing is learned here)."""
import time, torch
from models import *
torch.set_num_threads(2)
for dev in ("cuda",):
    for name, M, n, t in (("denoise", Denoiser, 1024, 2048), ("complete", Completer, 1024, 2048)):
        for arm in ("none", "ricci", "uniform", "shuffled"):
            m = M(arm).to(dev); x = torch.randn(16, n, 3, device=dev)*.5; y = torch.randn(16, t, 3, device=dev)*.5
            for i in range(13):
                if i == 3: torch.cuda.synchronize(); s = time.time()
                o = m(x); l = chamfer(o, y).mean() if not isinstance(o, tuple) else chamfer(o[0], y).mean()+chamfer(o[1], y).mean(); l.backward()
            torch.cuda.synchronize()
            print(dev, name, arm, "params", sum(p.numel() for p in m.parameters()), "ms/step", round((time.time()-s)*100, 1), "peak MB", torch.cuda.max_memory_allocated()//2**20, flush=True); torch.cuda.reset_peak_memory_stats()
