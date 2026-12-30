"""Networks whose layers can be applied to points (training) or to jets (exact geometry)."""
import torch
import torch.nn as nn
from jets import ACT, linear, compose, add, scale

FN = {"gelu": nn.functional.gelu, "softplus": nn.functional.softplus, "tanh": torch.tanh, "relu": torch.relu}


class Net(nn.Module):
    """step=None: plain MLP h -> act(Wh+b). Otherwise residual h -> h + step * act(Wh+b) (the repo's block)."""
    def __init__(self, width=32, depth=10, step=None, act="gelu"):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.out = nn.Linear(width, 1)
        self.step, self.act = step, act

    def forward(self, h):
        for l in self.layers:
            a = FN[self.act](l(h))
            h = a if self.step is None else h + self.step * a
        return self.out(h).squeeze(-1)

    @torch.no_grad()
    def jets(self, X):
        """Feature jets of the input and every hidden layer, and the jet of the output logit."""
        feats = [X]
        for l in self.layers:
            a = compose(linear(feats[-1], l.weight, l.bias), ACT[self.act])
            feats.append(a if self.step is None else add(feats[-1], scale(a, self.step)))
        q = linear(feats[-1], self.out.weight, self.out.bias)
        return feats, {k: x.squeeze(-1) for k, x in q.items()}
