"""
Sweep runner for the multiclass and Transformer extensions of
"Neural Feature Geometry Evolves as Discrete Ricci Flow".

Every (dataset, model configuration, seed) run is saved to its own .npz file under results/, so a sweep can be stopped
and restarted: finished runs are skipped.

Modes
-----
analyze   Train to >= 99% training accuracy (as in the paper), then compute on the test point cloud
          - local Ricci evolution coefficients          (paper Sec. 4.1)
          - layer Ricci coefficients                    (paper Sec. 4.4)
          - modularity, multiway normalized cut, curvature gap, spectral gap and
            per-class-pair curvature for every layer    (paper Sec. 4.2)
overfit   Train for a fixed number of epochs and record train/test accuracy and local Ricci
          coefficients every few epochs                 (paper Sec. 4.3)

Examples (run from the repository root)
--------
python experiments/run_sweep.py analyze --model mlp --datasets MNIST-10 FMNIST-10 --seeds 10
python experiments/run_sweep.py analyze --model vit --datasets MNIST-1v7 MNIST-10 --dims 64 --depths 2 4 6 8
python experiments/run_sweep.py overfit --model mlp --datasets MNIST-10 --widths 50 --depths 7 --epochs 3000 --every 100
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from community_structure import CommunityStructure          # noqa: E402
from datasets import MulticlassDatasetFactory as MDF         # noqa: E402
from helpers import train_model, train_model_with_ricci_coefs  # noqa: E402
from neural_networks import DNN                               # noqa: E402
from neural_networks_with_residual_connection import ResNet   # noqa: E402
from ricci_coefficients import Ricci_Coefficients             # noqa: E402
from transformer_networks import ViT                          # noqa: E402

warnings.filterwarnings("ignore", message="One hop-neighbors are not connected")

# ------------------------------------------------------------------------------------------------
# Datasets. Binary ones reproduce the paper's tasks (500 test points per class = 1000 points);
# multiclass ones keep the curvature point cloud at 1000 balanced test points.
# ------------------------------------------------------------------------------------------------
DATASETS = {
    # paper's binary tasks
    "MNIST-1v7":  dict(kind="vision", name="MNIST",  classes=(1, 7), n_train=None, n_test=500),
    "MNIST-6v9":  dict(kind="vision", name="MNIST",  classes=(6, 9), n_train=None, n_test=500),
    "FMNIST-SvS": dict(kind="vision", name="FMNIST", classes=(7, 5), n_train=None, n_test=500),  # sneaker vs sandal
    "FMNIST-SvD": dict(kind="vision", name="FMNIST", classes=(6, 3), n_train=None, n_test=500),  # shirt vs dress
    "CIFAR-CvP":  dict(kind="vision", name="CIFAR",  classes=(0, 1), n_train=None, n_test=500),  # plane vs car
    # multiclass tasks
    "MNIST-4":    dict(kind="vision", name="MNIST",  classes=(1, 4, 7, 9), n_train=1500, n_test=250),
    "MNIST-10":   dict(kind="vision", name="MNIST",  classes=None, n_train=1000, n_test=100),
    "FMNIST-10":  dict(kind="vision", name="FMNIST", classes=None, n_train=1000, n_test=100),
    "CIFAR-10":   dict(kind="vision", name="CIFAR",  classes=None, n_train=500,  n_test=100),
    # synthetic multiclass tasks (1000 train and 1000 test points)
    "Circles-3":  dict(kind="synthetic", fn="make_k_circles", num_classes=3),
    "Circles-5":  dict(kind="synthetic", fn="make_k_circles", num_classes=5),
    "Spirals-3":  dict(kind="synthetic", fn="make_k_spirals", num_classes=3),
    "Spirals-5":  dict(kind="synthetic", fn="make_k_spirals", num_classes=5),
    "Tori-3":     dict(kind="synthetic", fn="make_k_tori",    num_classes=3),
}

_DATA_CACHE = {}


def load_dataset(name, device):
    """Returns X_train, y_train, X_test, y_test, num_classes. The data is fixed across seeds (seed 0)."""
    if name in _DATA_CACHE:
        return _DATA_CACHE[name]
    spec = DATASETS[name]
    if spec["kind"] == "vision":
        X_tr, y_tr, X_te, y_te = MDF.load_vision(spec["name"], classes=spec["classes"],
                                                 n_train_per_class=spec["n_train"], n_test_per_class=spec["n_test"],
                                                 device=device, seed=0, root=os.path.join(ROOT, "data"))
        K = 10 if spec["classes"] is None else len(spec["classes"])
    else:
        fn = getattr(MDF, spec["fn"])
        K = spec["num_classes"]
        X_tr, y_tr = fn(n=1000, num_classes=K, seed=0)
        X_te, y_te = fn(n=1000, num_classes=K, seed=1)
        X_tr, y_tr, X_te, y_te = (t.to(device) for t in (X_tr, y_tr, X_te, y_te))
    _DATA_CACHE[name] = (X_tr, y_tr, X_te, y_te, K)
    return _DATA_CACHE[name]


# ------------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------------
def model_configs(args):
    """List of (config name, kwargs) for the chosen model family."""
    if args.model in ("mlp", "resnet"):
        return [(f"w{w}_d{d}", dict(width=w, depth=d)) for w in args.widths for d in args.depths]
    if args.model == "vit":
        return [(f"e{e}_d{d}", dict(embed_dim=e, depth=d)) for e in args.dims for d in args.depths]
    raise ValueError(args.model)


def build_model(family, cfg, X, K, args):
    vision = X.dim() > 2
    in_dim = int(np.prod(X.shape[1:]))
    if family == "mlp":
        return DNN(in_dim, cfg["width"], cfg["depth"], vision_model=vision, num_classes=K)
    if family == "resnet":
        return ResNet(in_dim, cfg["width"], cfg["depth"], vision_model=vision, num_classes=K)
    if family == "vit":
        if not vision:
            raise ValueError("The ViT needs image data")
        size = X.shape[1]
        channels = X.shape[3] if X.dim() == 4 else 1
        patch = 7 if size == 28 else 4
        return ViT(image_size=size, patch_size=patch, in_channels=channels, embed_dim=cfg["embed_dim"],
                   depth=cfg["depth"], num_heads=args.heads, num_classes=K)
    raise ValueError(family)


def train_kwargs(family, args):
    """Paper's setting for MLPs (full-batch Adam); mini-batch AdamW for the ViT."""
    if family == "vit":
        return dict(batch_size=args.batch_size, optimizer="adamw", lr=args.lr if args.lr else 1e-3,
                    weight_decay=args.weight_decay, max_epochs=args.max_epochs or 300)
    return dict(batch_size=None, optimizer="adam", lr=args.lr if args.lr else 1e-3,
                weight_decay=args.weight_decay, max_epochs=args.max_epochs or 20000)


# Feature readouts analysed for each trained ViT: (name, feature_pool, feature_sublayers)
VIT_READOUTS = [("cls", "cls", False), ("mean", "mean", False), ("cls_sub", "cls", True)]


# ------------------------------------------------------------------------------------------------
# Runs
# ------------------------------------------------------------------------------------------------
def analyze_features(model, X_te, y_te, k, curvs, spectral=True):
    """All geometric measures for one feature readout of a trained model."""
    out = {}
    rc = Ricci_Coefficients(model, X_te, k)
    for curv in curvs:
        out[f"local__{curv}"] = rc.local_ricci_coefficient(curv)
        out[f"layer__{curv}"] = rc.layer_ricci_coefficient(curv)
    cm = CommunityStructure(model).all_metrics(X_te, y_te, k, curv=curvs[0], spectral=spectral)
    for key in ("modularity", "normalized_cut", "curvature_gap", "spectral_gap"):
        out[f"community__{key}"] = np.asarray(cm[key], dtype=float)
    out["community__pair_curvature"] = np.stack(cm["pair_curvature"])
    out["community__pair_counts"] = np.stack(cm["pair_counts"])
    return out


def run_one(mode, dataset, family, cfg_name, cfg, seed, args):
    out_dir = os.path.join(args.results, mode, dataset, f"{family}_{cfg_name}")
    path = os.path.join(out_dir, f"seed{seed}.npz")
    if os.path.exists(path) and not args.overwrite:
        return None
    os.makedirs(out_dir, exist_ok=True)

    X_tr, y_tr, X_te, y_te, K = load_dataset(dataset, args.device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(family, cfg, X_tr, K, args).to(args.device)
    k = max(1, int(round(args.k_frac * len(X_te))))
    tk = train_kwargs(family, args)
    t0 = time.time()
    result = {}

    if mode == "analyze":
        train_model(args.threshold, model, X_tr, y_tr, X_te, y_te, **tk)
        summary = dict(model.training_summary)
        t_train = time.time() - t0
        if family == "vit":
            for name, pool, sub in VIT_READOUTS:
                model.feature_pool, model.feature_sublayers = pool, sub
                for key, val in analyze_features(model, X_te, y_te, k, args.curvs, spectral=not args.no_spectral).items():
                    result[f"{name}__{key}"] = val
            model.feature_pool, model.feature_sublayers = "cls", False
        else:
            for key, val in analyze_features(model, X_te, y_te, k, args.curvs, spectral=not args.no_spectral).items():
                result[f"main__{key}"] = val
    elif mode == "overfit":
        tk.pop("max_epochs")
        train_accs, test_accs, coefs = train_model_with_ricci_coefs(
            args.epochs, model, X_tr, y_tr, X_te, y_te, calculate_ricci_coefs_every=args.every, k=k,
            curv=args.curvs[0], **tk)
        result["train_acc"] = np.asarray(train_accs)
        result["test_acc"] = np.asarray(test_accs)
        result["local"] = np.stack(coefs)
        result["epochs"] = np.arange(0, args.epochs, args.every)
        summary = dict(train_acc=train_accs[-1], test_acc=test_accs[-1], epochs=args.epochs, reached_threshold=None)
        t_train = None
    else:
        raise ValueError(mode)

    summary.update(dataset=dataset, model=family, config=cfg_name, seed=seed, num_classes=K, k=k,
                   seconds=round(time.time() - t0, 1), train_seconds=None if t_train is None else round(t_train, 1),
                   curvs=args.curvs, **cfg)
    np.savez_compressed(path, summary=json.dumps(summary), **result)
    with open(os.path.join(args.results, mode, "index.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["analyze", "overfit"])
    p.add_argument("--model", choices=["mlp", "resnet", "vit"], default="mlp")
    p.add_argument("--datasets", nargs="+", default=["MNIST-10"], help=f"any of {list(DATASETS)}")
    p.add_argument("--widths", type=int, nargs="+", default=[15, 25, 50], help="MLP/ResNet widths")
    p.add_argument("--depths", type=int, nargs="+", default=None, help="hidden layers (MLP) or blocks (ViT)")
    p.add_argument("--dims", type=int, nargs="+", default=[64], help="ViT embedding widths")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--curvs", nargs="+", default=["Approx-Ollivier-Ricci", "Augmented-Forman-Ricci"])
    p.add_argument("--k-frac", type=float, default=0.05, help="k as a fraction of the point cloud (paper: 5%%)")
    p.add_argument("--threshold", type=float, default=99.0, help="target training accuracy in percent")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=128, help="ViT mini-batch size")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=100, help="overfit mode: training epochs")
    p.add_argument("--every", type=int, default=10, help="overfit mode: evaluate every n epochs")
    p.add_argument("--no-spectral", action="store_true", help="skip the (dense) spectral gap")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.depths is None:
        args.depths = [4] if args.model == "vit" else [7, 10, 15]

    configs = model_configs(args)
    total = len(args.datasets) * len(configs) * args.seeds
    done = 0
    for dataset in args.datasets:
        for cfg_name, cfg in configs:
            for seed in range(args.seed_offset, args.seed_offset + args.seeds):
                done += 1
                s = run_one(args.mode, dataset, args.model, cfg_name, cfg, seed, args)
                tag = f"[{done}/{total}] {args.mode} {dataset} {args.model} {cfg_name} seed{seed}"
                if s is None:
                    print(f"{tag}: exists, skipped", flush=True)
                else:
                    print(f"{tag}: train {s['train_acc']:.1f}% test {s['test_acc']:.1f}% "
                          f"epochs {s['epochs']} ({s['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
