"""
One run of the "train by Ricci flow" experiment (binary classification).

Arms
  ce           standard supervised training (paper setup: BCE, Adam 1e-3, until 99% train acc)
  ricci        Ricci-flow loss only, no labels; evaluated by frozen linear probes
  ricci_label  Ricci-flow loss only, between-class edges get minimal curvature (labels enter
               only through the curvature target); no cross-entropy
  ce_ricci     BCE + lam * Ricci-flow loss
  random       untrained network (probe baseline)

Writes results/ricci_training/<dataset>/<tag>/seed<seed>.json
"""
import argparse, json, os, sys, time, warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from datasets import DatasetFactory
from ricci_training import FlowMLP, FlowCNN, ricci_loss, flow_loss, bridge_loss
from ricci_coefficients import Ricci_Coefficients
from community_structure import CommunityStructure

warnings.filterwarnings("ignore")


def load(name, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if name in ("circles", "4circles", "cylinders", "tori"):
        fn = {"circles": lambda: DatasetFactory.make_circles(noise=0.03),
              "4circles": DatasetFactory.make_4circles,
              "cylinders": DatasetFactory.make_cylinders,
              "tori": DatasetFactory.make_tori}[name]
        Xtr, ytr = fn()
        Xte, yte = fn()
    elif name.startswith("mnist"):  # e.g. mnist17
        cwd = os.getcwd(); os.chdir(ROOT)
        Xtr, ytr, Xte, yte = DatasetFactory.load_MNIST(digits=(int(name[5]), int(name[6])))
        os.chdir(cwd)
    elif name.startswith("fmnist"):  # e.g. fmnist57
        cwd = os.getcwd(); os.chdir(ROOT)
        Xtr, ytr, Xte, yte = DatasetFactory.load_fMNIST((int(name[6]), int(name[7])))
        os.chdir(cwd)
    elif name.startswith("cifar"):  # e.g. cifar01
        cwd = os.getcwd(); os.chdir(ROOT)
        Xtr, ytr, Xte, yte = DatasetFactory.load_CIFAR((int(name[5]), int(name[6])))
        os.chdir(cwd)
    else:
        raise ValueError(name)
    return Xtr.flatten(1).float(), ytr.float(), Xte.flatten(1).float(), yte.float()


CE_ARMS = ("ce", "ce_ricci", "ce_ricci_label", "ce_ricci_sched", "ce_bridge")


def schedule(step, a):
    """Weight multiplier in [0, 1]: linear warm-up, plateau, cosine anneal to 0, then CE only."""
    t = step / max(1, a.steps)
    if t < a.warmup:
        return t / a.warmup
    if t < a.hold:
        return 1.0
    if t < a.anneal_end:
        return 0.5 * (1 + np.cos(np.pi * (t - a.hold) / (a.anneal_end - a.hold)))
    return 0.0


def balanced_backward(model, ce, extra, weight):
    """Set grads to g_CE + weight * (|g_CE| / |g_extra|) * g_extra over the hidden layers, so
    `weight` is the true size of the extra term relative to CE. Needed because the extra terms
    are scale-free: their gradients grow like 1/feature scale and otherwise swamp CE."""
    hidden = list(model.hidden.parameters())
    g_ex = torch.autograd.grad(extra, hidden, retain_graph=True, allow_unused=True)
    ce.backward()
    norm = lambda gs: torch.sqrt(sum((g ** 2).sum() for g in gs if g is not None))
    n_ex = norm(g_ex)
    if not torch.isfinite(n_ex) or n_ex == 0:
        return
    scale = weight * norm([q.grad for q in hidden]) / n_ex
    for q, g in zip(hidden, g_ex):
        if g is not None:
            q.grad.add_(g, alpha=float(scale))


def train(model, arm, Xtr, ytr, a, log):
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    bce = nn.BCEWithLogitsLoss()
    n = len(Xtr)
    hist, reached = [], None
    for step in range(a.steps):
        bs = a.batch if arm in ("ce", "random") else min(a.batch, a.ricci_batch)
        if n > bs:
            idx = torch.randperm(n)[:bs]
            xb, yb = Xtr[idx], ytr[idx]
        else:
            xb, yb = Xtr, ytr
        feats = model.hidden_features(xb)
        loss, extra, weight = 0.0, None, 1.0
        first = a.depth // 2 if a.first_layer < 0 else a.first_layer
        if arm in CE_ARMS:
            loss = loss + bce(model.head(feats[-1]).squeeze(-1), yb)
        if arm in ("ricci", "ricci_label") or (arm in ("ce_ricci", "ce_ricci_label") and a.lam > 0):
            k = min(a.k_train, max(3, len(xb) // 4))  # small training sets: keep the graph sparse
            r = ricci_loss(feats, k, a.curv, a.eta, a.mode,
                           y=yb if arm in ("ricci_label", "ce_ricci_label") else None)
            extra, weight = r, (a.lam if arm.startswith("ce_") else 1.0)
        if arm == "ce_ricci_sched" and a.lam > 0 and schedule(step, a) > 0:
            k = min(a.k_train, max(3, len(xb) // 4))
            r = ricci_loss(feats, k, a.curv, a.eta, "corr", y=yb, first=first)
            extra, weight = r, a.lam * schedule(step, a)
        if arm == "ce_bridge" and a.lam > 0:
            k = min(a.k_train, max(3, len(xb) // 4))
            b = torch.stack([bridge_loss(feats[l], yb, k, a.curv, a.margin, not a.no_curvature, a.select) for l in range(max(first, 1), len(feats))])
            extra, weight = b.mean(), a.lam
        opt.zero_grad()
        if a.balance and arm in CE_ARMS and extra is not None:
            balanced_backward(model, loss, extra, weight)
            loss = loss.detach() + weight * extra.detach()
        else:
            if extra is not None:
                loss = loss + weight * extra
            loss.backward()
        opt.step()

        if step % a.eval_every == 0 or step == a.steps - 1:
            rec = {"step": step, "loss": float(loss)}
            if arm in CE_ARMS:
                with torch.no_grad():
                    acc = ((model(Xtr) > 0).float() == ytr).float().mean().item() * 100
                rec["train_acc"] = acc
                if acc >= a.stop_acc and reached is None:
                    reached = step
            hist.append(rec)
            log(rec)
            if reached is not None:
                break
    return hist, reached


@torch.no_grad()
def evaluate(model, arm, Xtr, ytr, Xte, yte, a):
    out = {}
    ftr = model.hidden_features(Xtr[: a.probe_n])
    fte = model.hidden_features(Xte)
    ytr_np, yte_np = ytr[: a.probe_n].numpy(), yte.numpy()
    probe = []
    for l, (A, B) in enumerate(zip(ftr, fte)):
        sc = StandardScaler().fit(A.numpy())
        clf = LogisticRegression(max_iter=3000).fit(sc.transform(A.numpy()), ytr_np)
        probe.append(clf.score(sc.transform(B.numpy()), yte_np) * 100)
    out["probe_acc_per_layer"] = probe
    out["probe_acc_last"] = probe[-1]
    out["knn_acc_last"] = KNeighborsClassifier(min(10, len(ytr_np))).fit(ftr[-1].numpy(), ytr_np).score(fte[-1].numpy(), yte_np) * 100
    out["head_acc"] = ((model(Xte) > 0).float() == yte).float().mean().item() * 100 if arm in CE_ARMS else None
    if a.light:
        return out
    last = fte[-1]
    out["dead_frac_last"] = float((last.abs().sum(0) == 0).float().mean())
    s = torch.linalg.svdvals(last - last.mean(0))
    p = s / (s.sum() + 1e-12)
    out["eff_rank_last"] = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    # Euclidean flow correlation (the quantity the loss acts on), per transition
    out["flow_corr_per_layer"] = [flow_loss(fte[l], fte[l + 1], a.k_eval, a.curv, return_stats=True)[1]
                                  for l in range(len(fte) - 1)]
    out["node_flow_corr_per_layer"] = [flow_loss(fte[l], fte[l + 1], a.k_eval, a.curv, mode="node_corr",
                                                 return_stats=True)[1] for l in range(len(fte) - 1)]
    # Paper's metrics (hop distances, k=k_eval) on the test set; may fail on collapsed features
    try:
        out["layer_ricci_coef"] = Ricci_Coefficients(model, Xte, a.k_eval).layer_ricci_coefficient(
            curv="Approx-Ollivier-Ricci").tolist()
    except Exception as e:
        out["layer_ricci_coef"] = None; out["layer_ricci_coef_error"] = repr(e)[:200]
    cs = CommunityStructure(model)
    try:
        out["curvature_gap"] = [float(v) for v in cs.curvature_gap(Xte, yte.numpy(), "Approx-Ollivier-Ricci", a.k_eval)]
    except Exception as e:
        out["curvature_gap"] = None; out["curvature_gap_error"] = repr(e)[:200]
    try:
        out["modularity"] = [float(v) for v in cs.modularity(Xte, yte.numpy(), a.k_eval)]
    except Exception as e:
        out["modularity"] = None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="circles")
    p.add_argument("--arm", default="ricci", choices=["ce", "ricci", "ricci_label", "ce_ricci", "ce_ricci_label", "ce_ricci_sched", "ce_bridge", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--width", type=int, default=25)
    p.add_argument("--k_train", type=int, default=20)
    p.add_argument("--k_eval", type=int, default=50)
    p.add_argument("--curv", default="approx_orc", choices=["approx_orc", "aug_forman", "forman"])
    p.add_argument("--eta", type=float, default=0.5)
    p.add_argument("--mode", default="flow", choices=["flow", "corr", "node_flow", "node_corr"])
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--ricci_batch", type=int, default=1024, help="batch size whenever the Ricci loss is used")
    p.add_argument("--stop_acc", type=float, default=99.0)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--probe_n", type=int, default=5000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--first_layer", type=int, default=-1, help="first feature layer for sched/bridge terms (-1 = depth//2)")
    p.add_argument("--warmup", type=float, default=0.1, help="sched: end of linear warm-up (fraction of steps)")
    p.add_argument("--hold", type=float, default=0.5, help="sched: end of full-weight plateau")
    p.add_argument("--anneal_end", type=float, default=0.8, help="sched: weight reaches 0 here; CE only afterwards")
    p.add_argument("--margin", type=float, default=2.0, help="bridge: push between-class edges beyond margin x mean edge length")
    p.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    p.add_argument("--select", default="all", choices=["all", "curv", "random", "closest", "none"], help="bridge: which 25%% of bridges to push")
    p.add_argument("--no_curvature", action="store_true", help="bridge: equal weights, no curvature (ablation)")
    p.add_argument("--balance", action="store_true", help="make lam the gradient-norm ratio extra/CE")
    p.add_argument("--n_train", type=int, default=0, help="stratified training subset size (0 = all)")
    p.add_argument("--light", action="store_true", help="accuracies only, skip geometry metrics")
    p.add_argument("--tag", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "ricci_training"))
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    tag = a.tag or {
        "ce": f"ce_d{a.depth}",
        "random": f"random_d{a.depth}",
        "ricci": f"ricci_{a.curv}_{a.mode}_eta{a.eta}_k{a.k_train}_d{a.depth}",
        "ricci_label": f"ricciL_{a.curv}_{a.mode}_eta{a.eta}_k{a.k_train}_d{a.depth}",
        "ce_ricci": f"ceR_lam{a.lam}_s{a.steps}_{a.curv}_{a.mode}_eta{a.eta}_k{a.k_train}_d{a.depth}",
        "ce_ricci_sched": f"ceRS_lam{a.lam}_s{a.steps}_w{a.warmup}-{a.hold}-{a.anneal_end}_from{a.first_layer}_{a.curv}_k{a.k_train}_d{a.depth}",
        "ce_bridge": f"ceB_lam{a.lam}_s{a.steps}_m{a.margin}_from{a.first_layer}_{a.curv}_k{a.k_train}_d{a.depth}",
        "ce_ricci_label": f"ceRL_lam{a.lam}_s{a.steps}_{a.curv}_{a.mode}_eta{a.eta}_k{a.k_train}_d{a.depth}",
    }[a.arm]
    if a.select != "all":
        tag = tag.replace("ceB_", f"ceBsel-{a.select}_")
    if a.no_curvature:
        tag = tag.replace("ceB_", "ceBflat_")
    if a.model == "cnn":
        tag += "_cnn"
    if a.n_train:
        tag = f"n{a.n_train}/" + tag
    path = os.path.join(a.out, a.dataset, tag, f"seed{a.seed}.json")
    if os.path.exists(path):
        print("exists", path); return
    os.makedirs(os.path.dirname(path), exist_ok=True)

    Xtr, ytr, Xte, yte = load(a.dataset, a.seed)
    if a.n_train:
        g = torch.Generator().manual_seed(10_000 + a.seed)  # same subset for every arm of a seed
        half = a.n_train // 2
        sel = []
        for c in (0, 1):
            idx = (ytr == c).nonzero(as_tuple=True)[0]
            sel.append(idx[torch.randperm(len(idx), generator=g)[:half]])
        sel = torch.cat(sel)
        Xtr, ytr = Xtr[sel], ytr[sel]
    torch.manual_seed(a.seed)
    model = FlowCNN(Xtr.shape[1]) if a.model == "cnn" else FlowMLP(Xtr.shape[1], a.width, a.depth)
    log = (lambda r: None) if a.quiet else (lambda r: print(r, flush=True))
    t0 = time.time()
    hist, reached = train(model, a.arm, Xtr, ytr, a, log) if a.arm != "random" else ([], None)
    t_train = time.time() - t0
    model.eval()
    res = evaluate(model, a.arm, Xtr, ytr, Xte, yte, a)
    res.update({"args": vars(a), "history": hist, "steps_to_stop": reached,
                "train_seconds": t_train, "eval_seconds": time.time() - t0 - t_train})
    with open(path, "w") as f:
        json.dump(res, f)
    print(f"{a.dataset} {tag} seed{a.seed}: probe_last={res['probe_acc_last']:.1f} "
          f"knn={res['knn_acc_last']:.1f} head={res['head_acc']} "
          f"ricci_coef={None if res.get("layer_ricci_coef") is None else np.round(res['layer_ricci_coef'], 2).tolist()} "
          f"train {t_train:.0f}s", flush=True)


if __name__ == "__main__":
    main()
