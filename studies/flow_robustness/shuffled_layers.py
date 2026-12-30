"""Shuffled-layer control: flow between true neighbouring layers against the same layers in random order (image draw 0)."""
import sys, numpy as np, torch
from gram_flow import step
torch.set_num_threads(1)
for n in sys.argv[1:]:
    G = list(torch.tensor(np.load(f"results/zoo/{n}_draw0_grams.npz")["G"]).double()); p = np.random.default_rng(0).permutation(len(G))
    f = lambda o: np.mean([step(G[a], G[b], 50, draws=1)["unique_excess"] for a, b in zip(o, o[1:])])
    print(f"{n}: true order {f(list(range(len(G)))):+.3f}, shuffled {f(list(p)):+.3f}", flush=True)
