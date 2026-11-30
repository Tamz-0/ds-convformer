from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss with label smoothing. alpha = weight of the positive (pMCI) class."""

    def __init__(self, gamma=2.0, alpha=0.5, smoothing=0.05):
        super().__init__()
        self.gamma, self.alpha, self.smoothing = gamma, alpha, smoothing

    def forward(self, logit, y):
        y_s = y * (1 - self.smoothing) + 0.5 * self.smoothing
        bce = F.binary_cross_entropy_with_logits(logit, y_s, reduction="none")
        p = torch.sigmoid(logit)
        p_t = p * y + (1 - p) * (1 - y)
        a_t = self.alpha * y + (1 - self.alpha) * (1 - y)
        return (a_t * (1 - p_t) ** self.gamma * bce).mean() * 2  # x2 keeps scale close to BCE at alpha=0.5


class WeightedBCE(nn.Module):
    def __init__(self, pos_weight=1.0, smoothing=0.05):
        super().__init__()
        self.pw, self.smoothing = pos_weight, smoothing

    def forward(self, logit, y):
        y_s = y * (1 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(
            logit, y_s, pos_weight=torch.tensor(self.pw, device=logit.device))


def aux_loss(pred, target, mask):
    """Smooth-L1 on hippocampal volumes; subjects without FastSurfer volumes are masked out."""
    if mask.sum() == 0:
        return pred.sum() * 0.0
    l = F.smooth_l1_loss(pred, target, reduction="none") * mask
    return l.sum() / mask.sum()


def build_criterion(name: str, n_pos: int, n_neg: int, gamma=2.0, smoothing=0.05):
    if name == "focal":
        return FocalLoss(gamma=gamma, alpha=n_neg / (n_pos + n_neg), smoothing=smoothing)
    if name == "bce":
        return WeightedBCE(pos_weight=n_neg / max(n_pos, 1), smoothing=smoothing)
    raise ValueError(name)
