import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer encoder block: x -> x + MHA(LN(x)) -> x + MLP(LN(x))."""

    def __init__(self, embed_dim, num_heads, mlp_ratio=2, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_ratio * embed_dim),
            nn.GELU(),
            nn.Linear(mlp_ratio * embed_dim, embed_dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, return_intermediate=False):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        after_attention = x
        x = x + self.drop(self.mlp(self.ln2(x)))
        if return_intermediate:
            return x, after_attention
        return x


class ViT(nn.Module):
    def __init__(self, image_size=28, patch_size=7, in_channels=1, embed_dim=64, depth=4, num_heads=4, mlp_ratio=2,
                 num_classes=2, dropout=0.0, pool="cls", feature_pool="cls", feature_sublayers=False):
        """
        Small Vision Transformer for studying feature geometry layer by layer.

        Args:
            image_size (int, optional): Height/width of the (square) input images. Defaults to 28.
            patch_size (int, optional): Patch size; image_size must be divisible by it. Defaults to 7 (16 tokens on MNIST).
            in_channels (int, optional): 1 for MNIST/FMNIST, 3 for CIFAR. Defaults to 1.
            embed_dim (int, optional): Token dimension. Defaults to 64.
            depth (int, optional): Number of Transformer blocks. Defaults to 4.
            num_heads (int, optional): Attention heads. Defaults to 4.
            mlp_ratio (int, optional): Hidden width of the block MLP relative to embed_dim. Defaults to 2.
            num_classes (int, optional): 2 gives one logit (binary, sigmoid); K > 2 gives K logits (softmax). Defaults to 2.
            dropout (float, optional): Dropout rate. Defaults to 0 (no regularization, as for the paper's MLPs).
            pool (str, optional): Token the classifier reads: "cls" or "mean" (mean of patch tokens). Defaults to "cls".
            feature_pool (str, optional): Per-sample vector returned by features() for each layer: "cls" or "mean".
                Defaults to "cls".
            feature_sublayers (bool, optional): If True, features() also returns the point cloud after the attention
                sub-layer of every block (2 points per block instead of 1). Defaults to False.
        """
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.image_size = image_size
        self.pool = pool
        self.feature_pool = feature_pool
        self.feature_sublayers = feature_sublayers
        num_patches = (image_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, 1 if num_classes <= 2 else num_classes)
        self.sigmoid = nn.Sigmoid()

    # ------------------------------------------------------------------------------------------
    def _to_nchw(self, x):
        """Accept (N, H, W) grayscale, (N, H, W, C) as stored by DatasetFactory for CIFAR, or (N, C, H, W)."""
        if x.dim() == 3:
            return x.unsqueeze(1)
        if x.dim() == 4 and x.shape[-1] == self.in_channels and x.shape[1] != self.in_channels:
            return x.permute(0, 3, 1, 2)
        return x

    def _embed(self, x):
        x = self.patch_embed(self._to_nchw(x)).flatten(2).transpose(1, 2)    # (N, T, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return torch.cat((cls, x), dim=1) + self.pos_embed                    # (N, T+1, D)

    @staticmethod
    def _pool(tokens, how):
        return tokens[:, 0] if how == "cls" else tokens[:, 1:].mean(dim=1)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input images.

        Returns:
            torch.Tensor: Raw logits (before sigmoid/softmax).
        """
        x = self._embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self._pool(self.norm(x), self.pool))

    def features(self, x, pool=None, sublayers=None):
        """
        Forward pass while saving one feature vector per sample at every layer.

        The returned sequence of point clouds is
            raw input (flattened)
            -> mean of the patch embeddings (the CLS token is identical for all inputs before the first block,
               so it cannot be used here)
            -> [after the attention sub-layer of block l, if sublayers] -> after block l, for l = 1..depth
            -> after the final LayerNorm
            -> output probabilities (sigmoid for binary, softmax for multiclass).
        After the embedding, each point is the CLS token (pool="cls") or the mean of the patch tokens (pool="mean").

        Args:
            x (torch.Tensor): Input images.
            pool (str, optional): Overrides self.feature_pool.
            sublayers (bool, optional): Overrides self.feature_sublayers.

        Returns:
            List[np.ndarray]: A list of Numpy arrays containing the features.
        """
        pool = self.feature_pool if pool is None else pool
        sublayers = self.feature_sublayers if sublayers is None else sublayers
        to_np = lambda t: t.detach().cpu().numpy()

        features = [to_np(x.reshape(x.shape[0], -1))]
        x = self._embed(x)
        features.append(to_np(x[:, 1:].mean(dim=1)))
        for block in self.blocks:
            x, mid = block(x, return_intermediate=True)
            if sublayers:
                features.append(to_np(self._pool(mid, pool)))
            features.append(to_np(self._pool(x, pool)))
        x = self.norm(x)
        features.append(to_np(self._pool(x, pool)))
        logits = self.head(self._pool(x, self.pool))
        out = self.sigmoid(logits) if self.num_classes <= 2 else logits.softmax(dim=-1)
        features.append(to_np(out))
        return features
