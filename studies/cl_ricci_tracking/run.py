"""One continual-learning run: 5 two-class tasks in order, with the layerwise Ricci flow measured
on every task's probe images before training and after every task.

    python run.py --dataset fmnist --method ewc --strength 1000 --seed 0 --out results/final

Writes <out>/<dataset>/<method>[_s<strength>]/seed<seed>.json  accuracies and per-layer summaries
       ...npz   per-image curvature and expansion (the raw flow) and CKA inputs' summaries
       ...pt    network state after every task, for the single official evaluation later
Only the training file is used here (90% training, 10% validation). The official test set is not loaded.
"""
import argparse, copy, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("RICCI_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))
sys.path[:0] = [str(HERE), str(REPO)]
from cl_data import load_raw, task_split
from ricci_metrics import curvature, hop_distances, knn_graph, pearson

METHODS = ("finetune", "ewc", "si", "lwf", "er", "agem", "joint")
KINDS = ("approx_orc", "aug_forman")
N_TASKS = 5


class Net(nn.Module):
    """Shared trunk (the repo's MLP or small CNN) with one logit head per task."""

    def __init__(self, dim):
        super().__init__()
        from ricci_training import FlowCNN, FlowMLP
        self.trunk = FlowCNN(dim) if dim == 3072 else FlowMLP(dim, 25, 8)
        width = self.trunk.head.in_features
        del self.trunk.head
        self.heads = nn.ModuleList(nn.Linear(width, 1) for _ in range(N_TASKS))

    def features(self, x):
        return self.trunk.hidden_features(x)

    def logits(self, x, t):
        return self.heads[t](self.features(x)[-1]).squeeze(-1)


bce = F.binary_cross_entropy_with_logits


class Memory:
    """Replay memory: 200 images in total, class-balanced over the classes seen so far."""

    def __init__(self, size, rng):
        self.size, self.rng, self.store = size, rng, {}

    def add_task(self, t, X, y):
        for c in (0, 1):
            ix = np.where(y.numpy() == c)[0]
            ix = self.rng.choice(ix, self.size // 2, replace=False)
            self.store[(t, c)] = X[ix]
        keep = self.size // len(self.store)
        self.store = {k: v[:keep] for k, v in self.store.items()}
        self.X = torch.cat(list(self.store.values()))
        self.t = torch.cat([torch.full((len(v),), k[0]) for k, v in self.store.items()])
        self.y = torch.cat([torch.full((len(v),), float(k[1])) for k, v in self.store.items()])

    def loss(self, net, batch):
        ix = torch.as_tensor(self.rng.choice(len(self.X), min(batch, len(self.X)), replace=False))
        h = net.features(self.X[ix])[-1]
        out = torch.stack([head(h).squeeze(-1) for head in net.heads], 1)
        return bce(out[torch.arange(len(ix)), self.t[ix]], self.y[ix])


def fisher(net, X, t, rng, n=1000):
    """Diagonal Fisher information of the trunk, labels sampled from the model."""
    params = list(net.trunk.parameters())
    F_ = [torch.zeros_like(p) for p in params]
    for i in rng.choice(len(X), min(n, len(X)), replace=False):
        z = net.logits(X[i:i + 1], t)
        lab = torch.bernoulli(torch.sigmoid(z.detach()))
        for f, g in zip(F_, torch.autograd.grad(bce(z, lab), params)):
            f += g ** 2 / min(n, len(X))
    return F_


def train_task(net, t, data, method, strength, a, rng, state):
    X, y = data[t]["X"], data[t]["y"]
    trunk = list(net.trunk.parameters())
    heads = [p for s in range(t + 1) for p in net.heads[s].parameters()] if method in ("joint", "er", "lwf") else list(net.heads[t].parameters())
    opt = torch.optim.Adam(trunk + heads, lr=a.lr)
    teacher = copy.deepcopy(net).eval() if method == "lwf" and t > 0 else None
    if method == "si":
        path, start = [torch.zeros_like(p) for p in trunk], [p.detach().clone() for p in trunk]
    mem = state.get("memory")
    for step in range(a.steps):
        opt.zero_grad()
        if method == "joint":                      # all tasks seen so far, equal share of each batch
            loss = 0
            for s in range(t + 1):
                ix = torch.as_tensor(rng.integers(len(data[s]["X"]), size=a.batch // (t + 1)))
                loss = loss + bce(net.logits(data[s]["X"][ix], s), data[s]["y"][ix]) / (t + 1)
            loss.backward()
            opt.step()
            continue
        ix = torch.as_tensor(rng.integers(len(X), size=a.batch))
        xb, yb = X[ix], y[ix]
        h = net.features(xb)[-1]
        loss = bce(net.heads[t](h).squeeze(-1), yb)
        if method == "ewc" and t > 0:
            loss = loss + 0.5 * strength * sum((f * (p - q) ** 2).sum() for F_, Q in state["ewc"] for f, p, q in zip(F_, trunk, Q))
        elif method == "lwf" and t > 0:
            with torch.no_grad():
                ht = teacher.features(xb)[-1]
                soft = [torch.sigmoid(teacher.heads[s](ht) / 2) for s in range(t)]
            loss = loss + strength * 4 * sum(bce(net.heads[s](h) / 2, soft[s]) for s in range(t)) / t
        elif method == "er" and t > 0:
            loss = loss + mem.loss(net, a.batch)
        if method == "si":
            task_grad = torch.autograd.grad(loss, trunk, retain_graph=True)
            before = [p.detach().clone() for p in trunk]
            if t > 0:
                loss = loss + strength * sum((o * (p - q) ** 2).sum() for o, p, q in zip(state["omega"], trunk, state["anchor"]))
        if method == "agem" and t > 0:
            ref = torch.autograd.grad(mem.loss(net, a.batch), trunk)
        loss.backward()
        if method == "agem" and t > 0:
            dot = sum((p.grad * g).sum() for p, g in zip(trunk, ref))
            sq = sum((g ** 2).sum() for g in ref)
            if dot < 0 and sq > 1e-20:      # a vanished replay gradient has no direction to protect
                scale = dot / sq
                for p, g in zip(trunk, ref):
                    p.grad.sub_(scale * g)
        opt.step()
        if method == "si":
            for w, g, p, b in zip(path, task_grad, trunk, before):
                w -= g * (p.detach() - b)
    # after the task
    if method == "ewc":
        state.setdefault("ewc", []).append((fisher(net, X, t, rng), [p.detach().clone() for p in trunk]))
    if method == "si":
        new = [(w / ((p.detach() - s) ** 2 + 1e-3)).clamp(min=0) for w, p, s in zip(path, trunk, start)]
        state["omega"] = [o + n for o, n in zip(state["omega"], new)] if "omega" in state else new
        state["anchor"] = [p.detach().clone() for p in trunk]
    if method in ("er", "agem"):
        state["memory"].add_task(t, X, y)
    return float(loss.detach())


@torch.no_grad()
def flow_state(net, x, ks):
    """Per-image curvature and expansion in every layer, the paper's layer coefficients, and features."""
    feats = [f.detach() for f in net.features(x)]
    out = {"feats": feats}
    for k in ks:
        graphs = [knn_graph(f, k) for f in feats]
        curv = {kd: [] for kd in KINDS}
        eta, coef = [], {kd: [] for kd in KINDS}
        for l, A in enumerate(graphs):
            deg = A.sum(1)
            for kd in KINDS:
                curv[kd].append(curvature(A, kd).sum(1) / deg)
            if l + 1 < len(graphs):
                D = hop_distances(graphs[l + 1], A > 0)
                e = torch.where(A > 0, D, torch.zeros(())).sum(1) / deg - 1
                ok = torch.isfinite(e)
                for kd in KINDS:
                    coef[kd].append(pearson(curv[kd][l][ok], e[ok]) if ok.sum() > 2 else float("nan"))
                eta.append(e)
        out[k] = {"eta": torch.stack(eta), "coef": coef, **{kd: torch.stack(curv[kd]) for kd in KINDS}}
    return out


def cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    Ka, Kb = a @ a.T, b @ b.T
    den = float(Ka.norm() * Kb.norm())
    return float((Ka * Kb).sum()) / den if den > 1e-12 else float("nan")


def nmse(now, then):
    """Root-mean-square change per layer in units of the snapshot's own spread over images."""
    ok = torch.isfinite(now) & torch.isfinite(then)
    res = []
    for n, th, m in zip(now, then, ok):
        res.append(float(((n[m] - th[m]) ** 2).mean().sqrt() / th[m].std().clamp(min=1e-6)) if m.sum() > 2 else float("nan"))
    return res


def accuracy(net, X, y, t):
    with torch.no_grad():
        return float(((net.logits(X, t) > 0).float() == y).float().mean()) * 100


def linear_probe(net, d, rng):
    """Fresh logistic regression on the last hidden layer: is the old task still linearly readable?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    ix = rng.choice(len(d["X"]), 2000, replace=False)
    with torch.no_grad():
        A, B = net.features(d["X"][ix])[-1].numpy(), net.features(d["Xv"])[-1].numpy()
    sc = StandardScaler().fit(A)
    clf = LogisticRegression(max_iter=500).fit(sc.transform(A), d["y"][ix].numpy())
    return float((clf.predict(sc.transform(B)) == d["yv"].numpy()).mean()) * 100


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=("mnist", "fmnist", "cifar10"))
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--strength", type=float, default=0.0)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--memory", type=int, default=200)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--no_flow", action="store_true", help="accuracies only (tuning)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    tag = a.method + (f"_s{a.strength:g}" if a.method in ("ewc", "si", "lwf") else "")
    out = Path(a.out) / a.dataset / tag
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"seed{a.seed}.json"
    if final.exists():
        print("exists", final); return
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    X, y = load_raw(a.dataset, REPO / "data")["train"]
    scale = lambda ix: torch.from_numpy(X[ix]).float() / 255
    data = []
    for tr, va, pr in task_split(y):
        data.append({"X": scale(tr), "y": torch.tensor(y[tr] % 2).float(), "Xv": scale(va), "yv": torch.tensor(y[va] % 2).float(), "Xp": scale(pr)})
    del X
    net = Net(data[0]["X"].shape[1])
    state = {"memory": Memory(a.memory, rng)} if a.method in ("er", "agem") else {}
    rec = {"args": vars(a), "val_acc": [], "probe_acc": [], "loss": [], "flow": []}
    raw, ckpt, snaps, ks, t_flow = {}, [], {}, (50, 15), 0.0
    probe_rng = np.random.default_rng(1234)

    def measure(stage):
        nonlocal t_flow
        rec["val_acc"].append([accuracy(net, d["Xv"], d["yv"], t) for t, d in enumerate(data)])
        rec["probe_acc"].append([linear_probe(net, d, probe_rng) for d in data] if not a.no_flow else None)
        if a.no_flow:
            return
        t1 = time.time()
        for t, d in enumerate(data):
            f = flow_state(net, d["Xp"], ks)
            if stage == t + 1:
                snaps[t] = f                       # the flow right after this task was learned
            row = {"stage": stage, "task": t + 1}
            for k in ks:
                row[f"k{k}"] = {"coef": f[k]["coef"], "mean_eta": [float(e[torch.isfinite(e)].mean()) if torch.isfinite(e).any() else None for e in f[k]["eta"]],
                                "mean_curv": {kd: f[k][kd].mean(1).tolist() for kd in KINDS}}
                if t in snaps:
                    s = snaps[t][k]
                    row[f"k{k}"]["drift"] = {"eta": nmse(f[k]["eta"], s["eta"]), **{kd: nmse(f[k][kd], s[kd]) for kd in KINDS}}
            if t in snaps:
                row["cka"] = [cka(g, h) for g, h in zip(f["feats"], snaps[t]["feats"])]
            rec["flow"].append(row)
            raw[f"s{stage}_t{t + 1}_curv"] = f[50]["approx_orc"].numpy().astype(np.float16)
            raw[f"s{stage}_t{t + 1}_eta"] = f[50]["eta"].numpy().astype(np.float16)
        t_flow += time.time() - t1

    measure(0)
    for t in range(N_TASKS):
        rec["loss"].append(train_task(net, t, data, a.method, a.strength, a, rng, state))
        ckpt.append({k: v.clone() for k, v in net.state_dict().items()})
        measure(t + 1)
        print(f"{a.dataset} {tag} seed{a.seed} after T{t + 1}: val", [round(v, 1) for v in rec["val_acc"][-1]], f"{time.time() - t0:.0f}s", flush=True)
    M = np.array(rec["val_acc"])                   # rows: stage 0..5, columns: task
    just = np.array([M[t + 1, t] for t in range(N_TASKS)])
    rec["avg_acc"] = float(M[-1].mean())
    rec["learned_acc"] = float(just.mean())
    rec["forgetting"] = float((just[:-1] - M[-1, :-1]).mean())
    rec["seconds"], rec["seconds_flow"] = time.time() - t0, t_flow
    if not a.no_flow:
        np.savez_compressed(out / f"seed{a.seed}.npz", **raw)
        torch.save(ckpt, out / f"seed{a.seed}.pt")
    final.write_text(json.dumps(rec))


if __name__ == "__main__":
    main()
