"""Loss with an ignore label (label 2 = node partly outside the thorax mask)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedDiceCELoss(nn.Module):
    """Cross-entropy + soft Dice on the LN channel; voxels == ignore_label are excluded from both.

    logits: (B, 2, X, Y, Z); target: (B, 1, X, Y, Z) with values {0, 1, ignore_label}.
    Dice is a batch Dice (summed over the whole batch), because many patches
    contain no node and a per-patch Dice would be undefined or very noisy.
    """

    def __init__(self, ignore_label=2, ce_weight=1.0, dice_weight=1.0, smooth=1e-5):
        super().__init__()
        self.ignore_label = ignore_label
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits, target):
        logits = logits.float()
        t = target[:, 0].long()
        valid = t != self.ignore_label
        t_ce = t.masked_fill(~valid, -100)
        ce = F.cross_entropy(logits, t_ce, ignore_index=-100) if valid.any() else logits.sum() * 0

        p = torch.softmax(logits, dim=1)[:, 1] * valid
        g = (t == 1).float()
        inter = (p * g).sum()
        den = p.sum() + g.sum()
        dice = 1.0 - (2.0 * inter + self.smooth) / (den + self.smooth)
        return self.ce_weight * ce + self.dice_weight * dice, {"ce": float(ce.detach()), "dice_loss": float(dice.detach())}
