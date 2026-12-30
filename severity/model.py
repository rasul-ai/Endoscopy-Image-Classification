"""
Finding x grade classifier.

p(leaf | image) = p(finding | image) * p(grade | finding, image)

Grades of an ordinal finding come either from a softmax ("nominal") or from ordered
thresholds on one severity score ("ordinal"). With uc_heads="per_source" the UC grade
head is separate for each dataset, the usual way to combine differently labelled data;
it is the baseline that the shared scale has to beat.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .labels import CLASS15, FINDINGS, FINDING_NAMES, LEAVES, ORDINAL

UC_SOURCES = ("hyperkvasir", "limuc")


def build_backbone(name, pretrained=True):
    """Returns (feature extractor, feature size). Output of the extractor is (B, size)."""
    weights = "IMAGENET1K_V1" if pretrained else None
    if name == "resnet50":
        net = tvm.resnet50(weights=weights)
        size, net.fc = net.fc.in_features, nn.Identity()
    elif name == "convnext_tiny":
        net = tvm.convnext_tiny(weights=weights)
        size, net.classifier[2] = net.classifier[2].in_features, nn.Identity()
    else:
        raise ValueError(f"unknown backbone {name!r}")
    return net, size


class NominalHead(nn.Module):
    def __init__(self, size, n):
        super().__init__()
        self.fc = nn.Linear(size, n)

    def forward(self, x):
        return F.log_softmax(self.fc(x), dim=1)


class OrdinalHead(nn.Module):
    """Cumulative-link head: P(grade <= k) = sigmoid(threshold_k - score)."""

    def __init__(self, size, n):
        super().__init__()
        self.score = nn.Linear(size, 1)
        self.first = nn.Parameter(torch.tensor(-(n - 2) / 2.0))
        self.gaps = nn.Parameter(torch.full((n - 2,), 0.5413))  # softplus(0.5413) = 1

    def thresholds(self):
        return torch.cat([self.first[None], self.first + torch.cumsum(F.softplus(self.gaps), 0)])

    def forward(self, x):
        # float32: differences of sigmoids lose too much precision in half precision
        with torch.autocast(x.device.type, enabled=False):
            z = self.thresholds()[None] - self.score(x.float())
            low, high = F.logsigmoid(z[:, :1]), F.logsigmoid(-z[:, -1:])
            a, b = z[:, 1:], z[:, :-1]  # a > b: log(sigmoid(a) - sigmoid(b)), stable form
            mid = F.logsigmoid(a) + F.logsigmoid(-b) + torch.log(-torch.expm1(b - a))
            return torch.cat([low, mid, high], dim=1)


class SeverityModel(nn.Module):
    """Returns log p(leaf), shape (B, n_leaves)."""

    def __init__(self, backbone="resnet50", grade_head="ordinal", uc_heads="shared",
                 dropout=0.2, pretrained=True):
        super().__init__()
        if grade_head not in ("ordinal", "nominal") or uc_heads not in ("shared", "per_source"):
            raise ValueError((grade_head, uc_heads))
        self.backbone, size = build_backbone(backbone, pretrained)
        self.dropout = nn.Dropout(dropout)
        self.finding = nn.Linear(size, len(FINDING_NAMES))
        self.uc_heads = uc_heads
        self.grades = nn.ModuleDict()
        for f, grades in FINDINGS.items():
            if len(grades) == 1:
                continue
            head = OrdinalHead if grade_head == "ordinal" and f in ORDINAL else NominalHead
            if f == "uc" and uc_heads == "per_source":
                for s in UC_SOURCES:
                    self.grades[f"uc_{s}"] = head(size, len(grades))
            else:
                self.grades[f] = head(size, len(grades))

    def forward(self, images, sources=None):
        x = self.dropout(self.backbone(images))
        finding = F.log_softmax(self.finding(x), dim=1)
        out = []
        for k, (f, grades) in enumerate(FINDINGS.items()):
            if len(grades) == 1:
                out.append(finding[:, k:k + 1])
                continue
            if f == "uc" and self.uc_heads == "per_source":
                if sources is None:
                    raise ValueError("per-source UC heads need the source of each image")
                both = torch.stack([self.grades[f"uc_{s}"](x) for s in UC_SOURCES], dim=1)
                # sources without a UC head (no UC images) use the first; it does not matter there
                pick = torch.tensor([UC_SOURCES.index(s) if s in UC_SOURCES else 0 for s in sources],
                                    device=x.device)
                g = both[torch.arange(len(x), device=x.device), pick]
            else:
                g = self.grades[f](x)
            out.append(finding[:, k:k + 1] + g)
        return torch.cat(out, dim=1)


class FlatModel(nn.Module):
    """Baseline: plain 15-class softmax. `backbone` may also name a CGLE model from cgle.MODELS."""

    def __init__(self, backbone="resnet50", dropout=0.2, pretrained=True):
        super().__init__()
        if backbone in ("resnet50", "convnext_tiny"):
            net, size = build_backbone(backbone, pretrained)
            self.net = nn.Sequential(net, nn.Dropout(dropout), nn.Linear(size, len(CLASS15)))
        else:
            from cgle import MODELS
            self.net = MODELS[backbone]()

    def forward(self, images, sources=None):
        return F.log_softmax(self.net(images).float(), dim=1)


def set_loss(log_probs, masks, weights=None):
    """-log of the probability given to the allowed set. With one allowed leaf this is cross-entropy.

    log_probs (B, L); masks (B, L) bool, at least one True per row.
    """
    if not masks.any(dim=1).all():
        raise ValueError("every image needs at least one allowed leaf")
    loss = -torch.logsumexp(log_probs.float().masked_fill(~masks, float("-inf")), dim=1)
    if weights is None:
        return loss.mean()
    return (loss * weights).sum() / weights.sum()
