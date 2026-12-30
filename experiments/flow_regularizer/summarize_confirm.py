"""Follow-up check tables and figure (validation images, 40% wrong labels). Run: python summarize_confirm.py"""
import json, math, sys
from pathlib import Path
from statistics import mean, stdev
H = Path(__file__).parent; R = H / "results"; sys.path.insert(0, str(H / "ml_pipeline"))
ARMS = [("mixup", "Mixup", "#333333"), ("decay", "Stronger weight decay", "#333333"), ("ricci", "Ricci target", "#257de0"), ("shared", "Shared-neighbour count", "#00a27a"), ("smooth", "Label smoothing", "#333333"), ("ce", "Cross-entropy only", "#333333"), ("random", "Shuffled curvature", "#00a27a"), ("keep", "No curvature", "#00a27a")]
F = {k: {s: json.loads(p.read_text()) for s in (3, 4, 5) if (p := R / f"confirm/noise40/{k}/seed{s}.json").exists()} for k, _, _ in ARMS}
done = sum(map(len, F.values())); print(done, "of 24 runs")
print("arm: lam | final acc per seed, mean | peak | ece | nll | pgd1 | pgd2 | wrong labels fitted")
for k, r in F.items():
    m = lambda q: mean(x[q] for x in r.values())
    print(f"{k:7s} {next(iter(r.values()))['args']['lam']:<6}", [round(x["val_acc"], 2) for x in r.values()], f"{m('val_acc'):.2f} | {mean(max(h['val_acc'] for h in x['history']) for x in r.values()):.2f} | {m('val_ece'):.1f} | {m('val_nll'):.3f} | {m('val_pgd1'):.1f} | {m('val_pgd2'):.1f} | {m('wrong_labels_fitted'):.1f}")
print("ricci minus each arm, final accuracy (mean +- 95% CI)")
for k in F:
    d = [F["ricci"][s]["val_acc"] - F[k][s]["val_acc"] for s in F[k] if s in F["ricci"]]
    if k != "ricci" and len(d) > 1:
        print(f"  {k:7s}", [round(x, 2) for x in d], f"{mean(d):+.2f} +- {({2: 12.706, 3: 4.303}[len(d)]) * stdev(d) / math.sqrt(len(d)):.2f}")
if done == 24:
    import guard, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180})
    fig, a = plt.subplots(figsize=(8, 4.2))
    for i, (k, n, c) in enumerate(ARMS):
        v = [x["val_acc"] for x in F[k].values()]
        a.scatter(v, [i] * 3, color=c, s=32, alpha=.7, edgecolor="white"); a.scatter([mean(v)], [i], marker="|", s=300, lw=2.5, color=c); a.annotate(f"{mean(v):.1f}", (mean(v), i - .3), ha="center", fontsize=9)
    a.set_yticks(range(8), [n for _, n, _ in ARMS]); a.set_ylim(7.5, -.7); a.grid(axis="x", color="#e7e7e7"); a.set_xlabel("final validation accuracy (%), 40% wrong labels")
    a.set_title("Blue: Ricci target. Green: its controls. Black: standard training.", loc="left", fontsize=10); fig.tight_layout()
    guard.fig(12, "confirm", fig, "Dots are the three new seeds, bars are means. All methods train on the same images with 40% wrong labels and are scored on 5,000 correctly labelled held-back images.", H / "ml_pipeline")
