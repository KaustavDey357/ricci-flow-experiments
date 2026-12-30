"""Pick each loss's learning rate from the seed-100 trials by what that loss is supposed to do, never by a flow measure."""
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); chosen, table = {}, []
for s in ("ce", "simclr", "vicreg", "ae", "reg"):
    best = None
    for lr in (0.03, 0.1, 0.3):
        r = json.loads((root / "tuning" / s / f"lr{lr:g}_seed100" / "done.json").read_text())
        if "failed" in r: table.append((s, lr, r["failed"])); continue
        score = r["probe_acc"] if s in ("simclr", "vicreg") else -r["hist"][-1]["val"]
        table.append((s, lr, f"val objective {r['hist'][-1]['val']:.4f}", f"linear probe {r['probe_acc']:.4f}"))
        if best is None or score > best[0]: best = (score, lr)
    chosen[s] = best[1]
chosen |= {"ce_randlab": chosen["ce"], "untrained": 0.1, **{k: chosen["simclr"] for k in ("simclr_randpair", "mix25", "mix50", "mix75")}}
for t in table: print(*t)
(root / "selected_lr.json").write_text(json.dumps(chosen, indent=1)); print("SELECTED", chosen)
