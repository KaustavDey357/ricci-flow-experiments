"""Stage 1 tables from results/ (validation images). Run anywhere: python summarize.py"""
import json, math
from pathlib import Path
from statistics import mean, stdev
R, KINDS, LAMS = Path(__file__).parent / "results", ["ricci", "anti", "random", "keep"], [0.1, 1.0, 10.0]
def get(p): return json.loads((R / p).read_text())
ci = lambda v: 4.303 * stdev(v) / math.sqrt(len(v))
for st in ("small10", "noise40"):
    print(f"\n## {st}\ntuning, seed 100, val acc at strength 0.1 / 1 / 10")
    for k in KINDS: print(f"  {k:7s}", [round(get(f"tune/{st}/{k}_lam{l}/seed100.json")["val_acc"], 2) for l in LAMS])
    F = {k: [get(f"final/{st}/{k}/seed{s}.json") for s in (0, 1, 2)] for k in ["ce"] + KINDS}
    print("final: lam | val acc per seed | mean | peak during training | ece | nll | pgd1 | pgd2 | wrong labels fitted | corr, grad ratio, capped (last tenth)")
    for k, r in F.items():
        m = lambda q: mean(x[q] for x in r); h = [x["history"][-1] for x in r]
        print(f"  {k:7s} {r[0]['args']['lam']:<5}", [round(x["val_acc"], 2) for x in r], f"{m('val_acc'):.2f} | {mean(max(q['val_acc'] for q in x['history']) for x in r):.2f} | {m('val_ece'):.2f} | {m('val_nll'):.3f} | {m('val_pgd1'):.1f} | {m('val_pgd2'):.1f} |",
              "-" if r[0]["wrong_labels_fitted"] is None else f"{m('wrong_labels_fitted'):.1f}", "|", [round(mean(q[c] for q in h), 4) for c in ("corr", "grad_ratio", "capped")] if k != "ce" else "")
    print("ricci minus each arm, points (per seed, mean +- 95% CI)")
    for k in ("ce", "anti", "random", "keep"):
        for q in ("val_acc", "val_ece", "val_pgd1"):
            d = [a[q] - b[q] for a, b in zip(F["ricci"], F[k])]
            print(f"  vs {k:7s} {q:8s}", [round(x, 2) for x in d], f"{mean(d):+.2f} +- {ci(d):.2f}")
