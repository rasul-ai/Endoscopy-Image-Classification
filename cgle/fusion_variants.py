"""
Fusion variants in which the local branch reaches the classifier.

In `cgle.model.LAG` both branches are pooled to a single token, so the softmax
runs over one key, every attention weight is 1, and the local query has no
effect on the output. The variants below keep the same two branches and the
same MLP head as `LAG` and change only the fusion step:

  CGLETokens    4 strip queries attend to the 64 positions of the 8x8 global
                map, with a residual connection from the strip tokens.
  CGLEResidual  single-token attention as in `LAG`, plus a projected residual
                from the local features (additive fusion; weights are still 1).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CNNwithSE, SEResNet, Classifier
from .model import CrossAttention

NUM_STRIPS = 4
FEATURE_DIM = 64            # channels per strip and of the global map
GLOBAL_TOKENS = 8 * 8       # SEResNet outputs (B, 64, 8, 8)


def strip_features(cnn, image):
    """Pooled features of each horizontal strip: (B, NUM_STRIPS, FEATURE_DIM)."""
    h_step = image.shape[2] // NUM_STRIPS
    tokens = []
    for i in range(NUM_STRIPS):
        h_end = (i + 1) * h_step if i < NUM_STRIPS - 1 else image.shape[2]
        part = cnn(image[:, :, i * h_step:h_end, :])
        tokens.append(F.adaptive_avg_pool2d(part, (1, 1)).flatten(1))
    return torch.stack(tokens, dim=1)


def global_feature_map(backbone, image):
    """Global feature map of the resized image: (B, FEATURE_DIM, 8, 8)."""
    return backbone(F.interpolate(image, size=(224, 224), mode='bilinear', align_corners=False))


class CrossAttentionWithWeights(CrossAttention):
    """`CrossAttention` that also returns its weights, (B, heads, N_q, N_kv)."""

    def forward(self, query, key, value):
        def split_heads(x):
            return x.view(x.shape[0], x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.query_proj(query))
        k = split_heads(self.key_proj(key))
        v = split_heads(self.value_proj(value))

        weights = F.softmax(q @ k.transpose(-2, -1) / self.head_dim ** 0.5, dim=-1)
        attended = (weights @ v).transpose(1, 2).flatten(2)
        return self.out_proj(attended), weights


class CGLETokens(nn.Module):
    """
    Token-level cross-attention fusion.

      queries     : 4 strip tokens            (B, 4, 64)
      keys/values : 8x8 global map as tokens  (B, 64, 64)
      fused       : LayerNorm(strips + attended), averaged over strips (B, 64)

    Positional embeddings are added to the attention inputs only; the residual
    carries the strip features themselves.
    """

    def __init__(self):
        super().__init__()
        self.cnn_se_model = CNNwithSE()
        self.backbone = SEResNet()
        self.classifier = Classifier()

        self.local_pos = nn.Parameter(torch.zeros(1, NUM_STRIPS, FEATURE_DIM))
        self.global_pos = nn.Parameter(torch.zeros(1, GLOBAL_TOKENS, FEATURE_DIM))
        nn.init.trunc_normal_(self.local_pos, std=0.02)
        nn.init.trunc_normal_(self.global_pos, std=0.02)

        self.cross_attention = CrossAttentionWithWeights(
            query_dim=FEATURE_DIM, key_dim=FEATURE_DIM,
            value_dim=FEATURE_DIM, output_dim=FEATURE_DIM,
        )
        self.fusion_norm = nn.LayerNorm(FEATURE_DIM)

    def forward(self, image, return_attention=False):
        """
        Returns logits (B, 15), or (logits, weights) if `return_attention`.
        weights[b, h, s] covers the 64 global positions for strip s; reshape it
        to (8, 8) (row-major) to overlay it on the image.
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        strips = strip_features(self.cnn_se_model, image)                                   # (B, 4, 64)
        global_tokens = global_feature_map(self.backbone, image).flatten(2).transpose(1, 2)  # (B, 64, 64)
        global_tokens = global_tokens + self.global_pos

        attended, weights = self.cross_attention(strips + self.local_pos, global_tokens, global_tokens)
        fused = self.fusion_norm(strips + attended).mean(dim=1)                             # (B, 64)

        logits = self.classifier(fused)
        return (logits, weights) if return_attention else logits


class CGLEResidual(nn.Module):
    """Additive fusion: LayerNorm(Linear(local) + single-token attention output)."""

    def __init__(self):
        super().__init__()
        self.cnn_se_model = CNNwithSE()
        self.backbone = SEResNet()
        self.classifier = Classifier()

        local_dim = NUM_STRIPS * FEATURE_DIM
        self.local_to_global_attention = CrossAttention(
            query_dim=local_dim, key_dim=FEATURE_DIM,
            value_dim=FEATURE_DIM, output_dim=FEATURE_DIM,
        )
        self.local_proj = nn.Linear(local_dim, FEATURE_DIM)
        self.fusion_norm = nn.LayerNorm(FEATURE_DIM)

    def forward(self, image):
        if image.dim() == 3:
            image = image.unsqueeze(0)

        local_features = strip_features(self.cnn_se_model, image).flatten(1)                 # (B, 256)
        global_features = global_feature_map(self.backbone, image).mean(dim=(2, 3))         # (B, 64)

        global_token = global_features.unsqueeze(1)
        attended = self.local_to_global_attention(
            local_features.unsqueeze(1), global_token, global_token
        ).squeeze(1)

        return self.classifier(self.fusion_norm(self.local_proj(local_features) + attended))
