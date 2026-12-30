"""One continual-learning run in which a frozen copy of the network protects earlier tasks.

    python run_cl.py --dataset fmnist --method ricci_new --strength 10 --seed 0 --out results/final

Same data split, networks, steps, optimiser and metrics as shared/tracking_run.py (a snapshot of the
tracking study's runner, which also provides EWC, SI, LwF, replay and joint training).

Methods: <what is kept>_<on which inputs>
  kept    ricci    edge curvature and edge expansion at every layer step (flow_preserve.py)
          lengths  the same without curvature (ablation)
          rel      all pairwise distances in every hidden layer (relational distillation)
          feat     the features of every hidden layer themselves (feature distillation)
  inputs  new      images of the task being learned, nothing stored (as LwF)
          mem      the 200 stored images, used without labels (same memory as replay)
Official held-out images are not loaded here; network states are saved for one later evaluation.
"""
import argparse, copy, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("RICCI_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))
sys.path[:0] = [str(HERE), str(HERE / "shared"), str(REPO)]
from cl_data import load_raw, task_split
from flow_preserve import flow_signature, pdist, preserve_flow
from tracking_run import Memory, N_TASKS, Net, accuracy, bce, linear_probe

KINDS = ("ricci", "lengths", "rel", "feat")


def keep_loss(kind, feats, old, k):
    """Distance between the network and its frozen copy, in units of the copy's own variance."""
    if kind in ("ricci", "lengths"):
        return preserve_flow(feats, flow_signature(old, k), k, use_curvature=kind == "ricci")
    total = 0
    for h, g in zip(feats[1:], old[1:]):
        a, b = (pdist(h), pdist(g)) if kind == "rel" else (h, g)
        total = total + ((a - b) ** 2).mean() / (b.var() + 1e-4)
    return total / (len(feats) - 1)


def train_task(net, t, d, kind, where, a, rng, memory, log):
    trunk = list(net.trunk.parameters())
    opt = torch.optim.Adam(trunk + list(net.heads[t].parameters()), lr=a.lr)
    teacher = copy.deepcopy(net).eval() if t > 0 and kind != "finetune" else None
    norm = lambda gs: float(torch.sqrt(sum((g ** 2).sum() for g in gs)))
    ce_max, capped, ratio = 0.0, 0, []
    for step in range(a.steps):
        ix = torch.as_tensor(rng.integers(len(d["X"]), size=a.batch))
        xb, yb = d["X"][ix], d["y"][ix]
        feats = net.features(xb)
        opt.zero_grad()
        loss = bce(net.heads[t](feats[-1]).squeeze(-1), yb)
        loss.backward(retain_graph=teacher is not None and where == "new")
        if teacher is not None:
            # The extra gradient may never exceed the largest cross-entropy gradient of this task,
            # so the protection cannot swamp learning (an unbalanced Ricci term did that before).
            ce_max = max(ce_max, norm([p.grad for p in trunk]))
            if where == "mem":
                xk = memory.X[torch.as_tensor(rng.choice(len(memory.X), min(a.batch, len(memory.X)), replace=False))]
                feats = net.features(xk)
            else:
                xk = xb
            with torch.no_grad():
                old = teacher.features(xk)
            extra = torch.autograd.grad(a.strength * keep_loss(kind, feats, old, a.k), trunk)
            size = norm(extra)
            if np.isfinite(size) and size > 0:
                shrink = min(1.0, ce_max / size)
                capped += shrink < 1
                ratio.append(size)
                for p, g in zip(trunk, extra):
                    p.grad.add_(g, alpha=shrink)
        opt.step()
    log["loss"].append(float(loss.detach()))
    log["capped_share"].append(capped / a.steps)
    log["extra_grad_median"].append(float(np.median(ratio)) if ratio else 0.0)
    if memory is not None:
        memory.add_task(t, d["X"], d["y"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=("mnist", "fmnist", "cifar10"))
    p.add_argument("--method", required=True, choices=["finetune"] + [f"{k}_{w}" for k in KINDS for w in ("new", "mem")])
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--memory", type=int, default=200)
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--save", action="store_true", help="save network states after every task")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    kind, where = (a.method.split("_") + ["new"])[:2]
    out = Path(a.out) / a.dataset / (a.method if kind == "finetune" else f"{a.method}_s{a.strength:g}")
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"seed{a.seed}.json"
    if final.exists():
        print("exists", final); return
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    X, y = load_raw(a.dataset, REPO / "data")["train"]
    scale = lambda ix: torch.from_numpy(X[ix]).float() / 255
    data = [{"X": scale(tr), "y": torch.tensor(y[tr] % 2).float(), "Xv": scale(va), "yv": torch.tensor(y[va] % 2).float()}
            for tr, va, _ in task_split(y)]
    del X
    net = Net(data[0]["X"].shape[1])
    memory = Memory(a.memory, rng) if where == "mem" else None
    rec = {"args": vars(a), "val_acc": [], "probe_acc": [], "loss": [], "capped_share": [], "extra_grad_median": []}
    states, probe_rng = [], np.random.default_rng(1234)

    def measure():
        rec["val_acc"].append([accuracy(net, d["Xv"], d["yv"], t) for t, d in enumerate(data)])
        rec["probe_acc"].append([linear_probe(net, d, probe_rng) for d in data])

    measure()
    for t in range(N_TASKS):
        train_task(net, t, data[t], kind, where, a, rng, memory, rec)
        states.append({k: v.clone() for k, v in net.state_dict().items()})
        measure()
    M, P = np.array(rec["val_acc"]), np.array(rec["probe_acc"])
    just = np.array([M[t + 1, t] for t in range(N_TASKS)])
    rec["avg_acc"] = float(M[-1].mean())
    rec["learned_acc"] = float(just.mean())
    rec["forgetting"] = float((just[:-1] - M[-1, :-1]).mean())
    rec["old_probe"] = float(P[-1, :-1].mean())
    rec["seconds"] = time.time() - t0
    if a.save:
        torch.save(states, out / f"seed{a.seed}.pt")
    final.write_text(json.dumps(rec))
    print(f"{a.dataset} {out.name} seed{a.seed}: avg {rec['avg_acc']:.1f} learned {rec['learned_acc']:.1f} forgetting {rec['forgetting']:.1f} "
          f"old-task probe {rec['old_probe']:.1f} capped {np.mean(rec['capped_share'][1:]):.2f} {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
