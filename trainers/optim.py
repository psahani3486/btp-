"""
Optimizer and learning-rate schedule.

Recipe (a standard, well-tested Re-ID setup):
  * Adam optimizer, base lr 3.5e-4, weight decay 5e-4.
  * Linear warm-up for the first `warmup_epochs`: the lr ramps from a small
    value up to base lr. Warm-up stabilises early training when the randomly
    initialised classifier produces large, noisy gradients into the pretrained
    backbone.
  * Step decay: multiply lr by `gamma` (0.1) at each milestone epoch.

The scheduler is stepped once per EPOCH.
"""

from bisect import bisect_right

import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupMultiStepLR(_LRScheduler):
    def __init__(self, optimizer, milestones, gamma=0.1,
                 warmup_factor=0.01, warmup_epochs=10, last_epoch=-1):
        self.milestones = sorted(milestones)
        self.gamma = gamma
        self.warmup_factor = warmup_factor
        self.warmup_epochs = warmup_epochs
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            # Linear ramp from warmup_factor*lr up to 1.0*lr.
            alpha = epoch / max(self.warmup_epochs, 1)
            factor = self.warmup_factor * (1 - alpha) + alpha
        else:
            factor = 1.0
        decay = self.gamma ** bisect_right(self.milestones, epoch)
        return [base_lr * factor * decay for base_lr in self.base_lrs]


def build_optimizer(cfg, model):
    o = cfg.get("optim", {})
    lr = o.get("base_lr", 3.5e-4)
    wd = o.get("weight_decay", 5e-4)
    name = o.get("name", "adam").lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd,
                               momentum=o.get("momentum", 0.9))
    raise ValueError(f"[optim] Unknown optimizer '{name}' (use 'adam' or 'sgd').")


def build_differential_optimizer(cfg, model, backbone_prefix="reliability_mgn.mgn."):
    """
    Build Adam/SGD optimizer with separate learning rates for the pretrained
    backbone (base_lr * backbone_lr_scale) and newly added heads/gates (base_lr).
    Only includes parameters with requires_grad=True.
    """
    o = cfg.get("optim", {})
    lr = o.get("base_lr", 3.5e-4)
    backbone_scale = o.get("backbone_lr_scale", 0.1)
    wd = o.get("weight_decay", 5e-4)
    name = o.get("name", "adam").lower()

    backbone_params, head_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith(backbone_prefix) or pname.startswith("mgn."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_scale})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})

    if name == "adam":
        return torch.optim.Adam(param_groups, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, weight_decay=wd,
                               momentum=o.get("momentum", 0.9))
    raise ValueError(f"[optim] Unknown optimizer '{name}' (use 'adam' or 'sgd').")


def build_scheduler(cfg, optimizer):
    o = cfg.get("optim", {})
    return WarmupMultiStepLR(
        optimizer,
        milestones=o.get("milestones", [30, 50]),
        gamma=o.get("gamma", 0.1),
        warmup_factor=o.get("warmup_factor", 0.01),
        warmup_epochs=o.get("warmup_epochs", 10),
    )
