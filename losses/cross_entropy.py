import torch
import torch.nn as nn

class CrossEntropyLabelSmooth(nn.Module):

    def __init__(self, num_classes, epsilon=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, logits, targets):

        log_probs = self.logsoftmax(logits)

        true_dist = torch.zeros_like(log_probs)
        true_dist.scatter_(1, targets.unsqueeze(1), 1)
        if self.epsilon > 0:
            true_dist = (1 - self.epsilon) * true_dist + self.epsilon / self.num_classes
        loss = (-true_dist * log_probs).sum(dim=1).mean()
        return loss

def build_id_loss(cfg, num_classes):

    eps = cfg.get("loss", {}).get("label_smoothing", 0.0)
    return CrossEntropyLabelSmooth(num_classes=num_classes, epsilon=eps)
