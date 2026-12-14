"""Adaptive branch reliability estimator and fusion wrapper over `MultiGranularNet`."""

import torch
"""Adaptive branch reliability estimator and fusion wrapper over `MultiGranularNet`."""

import torch.nn as nn
"""Adaptive branch reliability estimator and fusion wrapper over `MultiGranularNet`."""

import torch.nn.functional as F

from .mgn import MultiGranularNet, build_mgn
from .backbone import _weights_init_classifier

class ReliabilityMGN(nn.Module):
    """Phase 5 module that predicts per-sample reliability weights for MGN branches."""

    def __init__(self, mgn: MultiGranularNet, num_classes, hidden=128,
                 freeze_backbone=True, fused_logit_scale=1.0,
                 cosface_margin=0.0):
        super().__init__()
        self.mgn = mgn
        self.branch_names = list(mgn.branch_names)
        self.embed_dim = mgn.embed_dim
        self.freeze_backbone = freeze_backbone
        self.fused_logit_scale = float(fused_logit_scale)
        self.cosface_margin = float(cosface_margin)
        D = self.embed_dim
        n_branches = len(self.branch_names)

        self.rel_mlp = nn.Sequential(
            nn.Linear(n_branches * D, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, n_branches),
        )

        nn.init.normal_(self.rel_mlp[-1].weight, std=1e-3)
        nn.init.constant_(self.rel_mlp[-1].bias, 0.0)

        self.cls_fused = nn.Linear(D, num_classes)
        self.cls_fused.apply(_weights_init_classifier)

        if freeze_backbone:
            for p in self.mgn.parameters():
                p.requires_grad_(False)
            self.mgn.eval()

    def train(self, mode=True):
        """Keep the MGN backbone in eval mode when `freeze_backbone=True`."""
        super().train(mode)
        if self.freeze_backbone:
            self.mgn.eval()
        return self

    def _branch_outputs(self, x):
        """Run MGN and return `(branch_logits, branch_embeddings)`."""
        if self.freeze_backbone:
            with torch.no_grad():
                embs = self.mgn(x)
            return None, {b: embs[b].detach() for b in self.branch_names}
        out = self.mgn(x)
        if isinstance(out, tuple):
            return out[0], out[1]
        return None, out

    def reliability(self, normed_cat):
        """Map concatenated normalized branch features to simplex weights via softmax."""
        return torch.softmax(self.rel_mlp(normed_cat), dim=1)

    def _fuse(self, embs):
        """L2-normalize each branch and compute their reliability-weighted sum."""
        normed = {b: F.normalize(embs[b], p=2, dim=1) for b in self.branch_names}
        cat = torch.cat([normed[b] for b in self.branch_names], dim=1)
        weights = self.reliability(cat)
        fused = None
        for i, b in enumerate(self.branch_names):
            term = weights[:, i:i + 1] * normed[b]
            fused = term if fused is None else fused + term
        return fused, weights

    def _compute_fused_logits(self, fused, targets=None):
        """Compute classification logits using either CosFace margin or scaled linear head."""
        if self.cosface_margin > 0.0:
            x_hat = F.normalize(fused.float(), p=2, dim=1)
            w_hat = F.normalize(self.cls_fused.weight.float(), p=2, dim=1)
            cos_theta = torch.matmul(x_hat, w_hat.t()).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            if targets is not None:
                one_hot = torch.zeros_like(cos_theta)
                one_hot.scatter_(1, targets.view(-1, 1).long(), 1.0)
                phi = cos_theta - one_hot * self.cosface_margin
            else:
                phi = cos_theta
            return phi * self.fused_logit_scale
        return self.cls_fused(fused * self.fused_logit_scale)

    def forward_detailed(self, x, targets=None):
        """Return fused outputs alongside individual branch logits and embeddings."""
        branch_logits, embs = self._branch_outputs(x)
        fused, weights = self._fuse(embs)
        if not self.training:
            return {"fused": fused, "weights": weights, "embs": embs}
        return self._compute_fused_logits(fused, targets=targets), fused, weights, branch_logits, embs

    def forward(self, x, targets=None):
        """Return `(logits, fused, weights)` in train mode, or dict in eval mode."""
        _, embs = self._branch_outputs(x)
        fused, weights = self._fuse(embs)

        if not self.training:
            return {"fused": fused, "weights": weights, "embs": embs}
        return self._compute_fused_logits(fused, targets=targets), fused, weights

    def trainable_parameters(self):
        """Return only parameters with `requires_grad=True`."""
        return [p for p in self.parameters() if p.requires_grad]

def build_reliability(cfg, num_classes):
    """Build `ReliabilityMGN` wrapping a configured `MultiGranularNet`."""
    mgn = build_mgn(cfg, num_classes)
    m = cfg.get("model", {})
    return ReliabilityMGN(
        mgn, num_classes,
        hidden=m.get("rel_hidden", 128),
        freeze_backbone=m.get("freeze_backbone", True),
        fused_logit_scale=m.get("fused_logit_scale", 1.0),
        cosface_margin=m.get("cosface_margin", 0.0),
    )
