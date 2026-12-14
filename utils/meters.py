"""Running average meter and top-1 classification accuracy helper."""

class AverageMeter:
    """Tracks the current value, weighted sum, count, and running average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

def accuracy(logits, targets):
    """Compute top-1 classification accuracy in `[0, 1]`."""
    pred = logits.argmax(dim=1)
    correct = (pred == targets).sum().item()
    return correct / targets.size(0)
