"""Sanity check on real inputs: each model's loss or accuracy, attention rows, hook states, and text statistics."""
import torch, numpy as np
from models import *
for s in ("validation", "test"):
    a = articles(s); w = np.array([len(x.split()) for x in a]); print(s, len(a), "articles; words min/median/max", w.min(), np.median(w), w.max(), "duplicates", len(a) - len(set(a)))
print("articles shared by both splits:", len(set(articles("validation")) & set(articles("test"))))
for m in LANG:
    M = load(m); W = torch.tensor(windows(m, "validation", 16))
    with torch.no_grad(): print(m, "loss", round(float(M(input_ids=W, labels=W).loss), 3), flush=True)
    raw, nrm, A = states(M, dict(input_ids=W[:1])); L = A.shape[0]
    with torch.no_grad(): o = M(input_ids=W[:1], output_hidden_states=True)
    assert all(np.allclose(raw[l], o.hidden_states[l][0].numpy(), atol=1e-4) for l in range(L)); assert np.allclose(A.sum(-1), 1) and np.allclose(np.triu(A[0, 0], 1), 0)
X, y = images("validation", 10)
for m in VIS:
    M = load(m)
    with torch.no_grad(): p = M(pixel_values=X).logits.argmax(1).numpy()
    raw, nrm, A = states(M, dict(pixel_values=X[:1])); print(m, "accuracy on 100 Imagenette images", (p == y).mean(), raw.shape, A.shape)
