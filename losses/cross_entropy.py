"""
Identity classification loss for Re-ID (Phase 1).

Two options, chosen by config:
  * plain cross-entropy (nn.CrossEntropyLoss).
  * cross-entropy with label smoothing: instead of a hard 1-hot target, a small
    probability `eps` is spread over all other classes. This discourages the
    network from becoming over-confident and is a common, mild regulariser in
    Re-ID. Default eps=0.0 (i.e. plain CE) so the first baseline is pure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLabelSmooth(nn.Module):
    """Cross-entropy with optional label smoothing.

    Args:
        num_classes : number of identities.
        epsilon     : smoothing strength in [0, 1). 0.0 == plain cross-entropy.
    """

    def __init__(self, num_classes, epsilon=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, logits, targets):
        """
        logits  : [B, num_classes]
        targets : [B]  (int64 class indices)
        """
        log_probs = self.logsoftmax(logits)
        # Build a [B, num_classes] one-hot target on the right device.
        true_dist = torch.zeros_like(log_probs)
        true_dist.scatter_(1, targets.unsqueeze(1), 1)
        if self.epsilon > 0:
            true_dist = (1 - self.epsilon) * true_dist + self.epsilon / self.num_classes
        loss = (-true_dist * log_probs).sum(dim=1).mean()
        return loss


def build_id_loss(cfg, num_classes):
    """Build the identity loss from config (loss.label_smoothing)."""
    eps = cfg.get("loss", {}).get("label_smoothing", 0.0)
    return CrossEntropyLabelSmooth(num_classes=num_classes, epsilon=eps)
