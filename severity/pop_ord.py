"""
POP-Ord, the fixed-kernel ordinal method of OCP-PLL, as a comparison for `set_loss`.

    L. Ju et al., "Ordinal conformal partial-label prediction for medical image grading",
    Medical Image Analysis 116 (2027) 104399.
    Follows methods/pop_ord.py of https://github.com/PyJulie/ocp-pll at commit 64a9724
    (MIT License, Copyright (c) 2026 The OCP-PLL authors), with its default settings.

Every training image has a confidence for each allowed grade, and the loss is cross-entropy
against it. Confidences start from a Gaussian over grade distance, then follow the model's own
probabilities. Every few epochs, grades that stay unlikely are removed from the allowed set,
sooner the further they are from the most likely grade.

Difference from the original: the classes are this project's leaves. The allowed leaves of an
image belong to one finding, where they are neighbours, so index distance is grade distance.

Two properties to remember when reading results (both are checked in tests/test_severity.py):
  * With two neighbouring grades the Gaussian start is 50/50 for any sigma, as without grade order.
    All label sets in this project have at most two grades.
  * If the confidences came from the current model instead of the image's previous visit, and nothing
    was removed, the gradient would equal that of `set_loss`.
"""
import torch
import torch.nn as nn


class PopOrdLoss(nn.Module):
    def __init__(self, masks, sigma=1.0, alpha=0.5, window=5, theta=1e-3, inc=1e-3, warmup=10):
        """masks (N, L) bool: allowed leaves of every training image, in dataset order."""
        super().__init__()
        self.alpha, self.window, self.inc, self.warmup = alpha, window, inc, warmup
        allowed = masks.float()
        k = torch.arange(masks.shape[1], device=masks.device).float()
        affinity = allowed @ torch.exp(-(k[:, None] - k[None]) ** 2 / (2 * sigma ** 2))
        self.register_buffer("original", allowed)
        self.register_buffer("allowed", allowed.clone())
        self.register_buffer("confidence", self._normalise(affinity * allowed))
        self.register_buffer("history", torch.zeros(window, *masks.shape))
        self.register_buffer("theta", torch.tensor(theta, dtype=torch.float64))
        self.register_buffer("slot", torch.tensor(0))

    @staticmethod
    def _normalise(x):
        return x / x.sum(1, keepdim=True).clamp(min=1e-9)

    def forward(self, log_probs, index):
        c = self.confidence[index]
        # masked: a forbidden leaf may have log-probability -inf, and 0 * -inf is nan
        return -(c * log_probs.float().masked_fill(c == 0, 0)).sum(1).mean()

    @torch.no_grad()
    def update(self, log_probs, index):
        """After each step: confidence = the model's probabilities, restricted to the allowed leaves."""
        self.confidence[index] = self._normalise(log_probs.float().exp() * self.allowed[index])

    @torch.no_grad()
    def end_of_epoch(self, epoch):
        self.history[self.slot] = self.confidence
        self.slot.copy_((self.slot + 1) % self.window)
        if epoch < self.warmup or epoch % self.window:
            return
        mean = self.history.mean(0)
        relative = mean / mean.max(1, keepdim=True)[0].clamp(min=1e-9)
        k = torch.arange(mean.shape[1], device=mean.device).float()
        distance = (k[None] - mean.argmax(1)[:, None].float()).abs()
        before = self.allowed.clone()
        self.allowed[relative < self.theta.item() * (1 + self.alpha * distance)] = 0
        empty = self.allowed.sum(1) == 0
        self.allowed[empty] = self.original[empty]
        self.confidence.copy_(self._normalise(self.confidence * self.allowed))
        if self.theta < 0.4 and (before != self.allowed).sum() < 0.0001 * before.numel():
            self.theta *= 1 + self.inc
