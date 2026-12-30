"""Checks that need no training: known curvatures, Gauss-Bonnet, autograd agreement, recovery of a planted flow."""
import math, torch
from surfaces import grid, NAMES, Embedding, EULER
from geometry import layer_geometry, metric_jet, to_frame
from flowfit import fit_layer, roll_indices, analyse
from nets import Net
torch.set_num_threads(2)

for nm in NAMES:
    s = grid(nm); g = layer_geometry(s["X"], s["logdet"]); K = g["K"]
    print(f"{nm:12s} raw surface  K range {K.min():+.6f} {K.max():+.6f}  area {s['area']:.5f}  total K/2pi {float((s['w']*K).sum()*s['area']/2/math.pi):+.6f}  |gauss-brioschi| {float((K-g['K2']).abs().max()):.1e}")
R, r = 1., .4
s = grid("torus"); g = layer_geometry(s["X"], s["logdet"]); x = s["X"][(0, 0)]; rho = x[:, :2].norm(dim=1)
print("torus K vs formula max err", float((g["K"] - (rho - R) / r / (r * rho)).abs().max()))

# autograd agreement of the jets of a 3-layer net
torch.manual_seed(0); net = Net(32, 3, None, "gelu").double(); emb = Embedding()
from jets import var; import surfaces
dirn = torch.randn(32); net.jets = __import__("types").MethodType(Net.jets.__wrapped__, net)
def F(u, v):
    return net.jets(emb(surfaces._torus(*var(u, v))))[0][-1][(0, 0)][0] @ dirn
u, v = torch.tensor([.7], requires_grad=True), torch.tensor([2.1], requires_grad=True)
feats = {k: (x[0] @ dirn).detach() for k, x in net.jets(emb(surfaces._torus(*var(u, v))))[0][-1].items()}
D = lambda y, x: torch.autograd.grad(y.sum(), x, create_graph=True)[0]
f1 = D(F(u, v), u); f2 = D(f1, v); f3 = D(D(f1, u), v)
print("jet vs autograd: 1st", float((f1 - feats[(1, 0)]).abs()), "2nd", float((f2 - feats[(1, 1)]).abs()), "3rd", float((f3 - 2 * feats[(2, 1)]).abs()))

print("\nplanted flows, torus embedded: recovered a, R2 (ricci) / R2 (weighted)")
s = grid("torus"); F0 = emb(s["X"]); g = layer_geometry(F0, s["logdet"]); dq = torch.zeros(len(g["K"]), 2); rolls = roll_indices(48, 1, 99, 0, True)
M, K = g["g"], g["K"][:, None, None]
for nm, dg in (("ricci", -2 * .03 * K * M + .1 * M), ("weighted", -2 * .03 * (K * M + g["hess"]) + .1 * M)):
    dq = torch.randn(len(K), 2)
    o = fit_layer(g, M + dg, dq, s["w"], rolls); print(nm, {k: round(o[k], 4) for k in ("a", "r2_ricci", "a_w", "r2_wricci", "ceiling", "null95_ricci", "p_ricci")})

print("\nuntrained nets")
for nm in NAMES:
    s = grid(nm)
    for step in (None, 1., .1):
        torch.manual_seed(1); net = Net(32, 10, step).double()
        fits, summ, acc = analyse(net, s, emb, 19)
        print(nm, step, "total K/2pi last", round(summ[-1]["K_total"] / 2 / math.pi, 4), "check", f"{max(x['K_check'] for x in summ):.1e}", "cond", f"{max(x['cond'] for x in summ):.0f}", "K", [round(x["K_p99"], 1) for x in summ[::3]],
              "ricci", [round(f["r2_ricci"], 2) for f in fits[::3]], "a", [round(f["a"], 4) for f in fits[::3]], "wr", [round(f["r2_wricci"], 2) for f in fits[::3]], "ceil", [round(f["ceiling"], 2) for f in fits[::3]])
