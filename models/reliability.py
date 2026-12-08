"""
Adaptive Reliability Estimator (Phase 5) -- the MAIN research contribution.

Phase 4 gave us a multi-granular model with three branch embeddings
(global / local / fine) and fused them with a FIXED equal-weight average. It also
showed that the *best* granularity mix depends on occlusion: fine detail matters
more as occlusion grows. Phase 5 makes that mixing DYNAMIC and LEARNED, per image.

A small MLP looks at the three (L2-normalised) branch embeddings and predicts a
reliability distribution R = [Rg, Rl, Rf] (softmax, sums to 1). The retrieval
feature is the reliability-weighted sum:

        F = Rg * g_hat + Rl * l_hat + Rf * f_hat            (all 512-d)

No occlusion labels are used: R is learned purely to minimise the ID + triplet
loss on a training set that MIXES clean and synthetically-occluded images. When a
branch is corrupted, down-weighting it lowers the loss, so the MLP *learns* to
shift weight toward the surviving granularity -- exactly the thesis hypothesis.

Design choices (confirmed at kickoff):
  * INPUT = embeddings only. The MLP infers reliability from feature content; it
    is never told the occlusion. This is honest (works on any real image where
    occlusion is unknown) and is the clean research claim.
  * The Phase-4 backbone + branches are FROZEN. Only the reliability MLP and a
    fused-feature identity classifier train. This isolates the new component
    (any gain is attributable to adaptive fusion alone) and is tiny on VRAM.

Shapes (embed_dim D = 512, three branches):
    branch embeddings   : g, l, f      each [B, D]
    L2-normalise each   : g_hat, ...   each [B, D]
    concat              ->             [B, 3D]
    MLP 3D->hidden->3   ->             [B, 3]      (raw scores)
    softmax over 3      -> R           [B, 3]      (weights, sum to 1)
    weighted sum        -> F           [B, D]      (retrieval feature)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mgn import MultiGranularNet, build_mgn
from .backbone import _weights_init_classifier


class ReliabilityMGN(nn.Module):
    """Wraps a (frozen) MultiGranularNet with a reliability MLP + adaptive fusion."""

    def __init__(self, mgn: MultiGranularNet, num_classes, hidden=128,
                 freeze_backbone=True, fused_logit_scale=1.0,
                 cosface_margin=0.0):
        super().__init__()
        self.mgn = mgn
        self.branch_names = list(mgn.branch_names)          # ["global","local","fine"]
        self.embed_dim = mgn.embed_dim
        self.freeze_backbone = freeze_backbone
        self.fused_logit_scale = float(fused_logit_scale)
        self.cosface_margin = float(cosface_margin)
        D = self.embed_dim
        n_branches = len(self.branch_names)

        # Reliability MLP: 3D -> hidden -> n_branches (raw scores, softmaxed later).
        self.rel_mlp = nn.Sequential(
            nn.Linear(n_branches * D, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, n_branches),
        )
        # Small init on the final layer -> weights start near-uniform (~1/3 each),
        # i.e. Phase 5 begins essentially as Phase-4 fixed fusion, then adapts.
        nn.init.normal_(self.rel_mlp[-1].weight, std=1e-3)
        nn.init.constant_(self.rel_mlp[-1].bias, 0.0)

        # Identity classifier on the FUSED feature (for the ID loss).
        self.cls_fused = nn.Linear(D, num_classes)
        self.cls_fused.apply(_weights_init_classifier)

        if freeze_backbone:
            for p in self.mgn.parameters():
                p.requires_grad_(False)
            self.mgn.eval()

    def train(self, mode=True):
        """Keep the frozen backbone in eval() (frozen BN uses running stats)."""
        super().train(mode)
        if self.freeze_backbone:
            self.mgn.eval()
        return self

    def _branch_outputs(self, x):
        """Run MGN; returns (branch_logits_or_None, embs_dict)."""
        if self.freeze_backbone:
            with torch.no_grad():
                embs = self.mgn(x)
            return None, {b: embs[b].detach() for b in self.branch_names}
        out = self.mgn(x)
        if isinstance(out, tuple):
            return out[0], out[1]
        return None, out

    def reliability(self, normed_cat):
        """normed_cat [B, 3D] -> softmax reliability weights [B, 3]."""
        return torch.softmax(self.rel_mlp(normed_cat), dim=1)

    def _fuse(self, embs):
        normed = {b: F.normalize(embs[b], p=2, dim=1) for b in self.branch_names}
        cat = torch.cat([normed[b] for b in self.branch_names], dim=1)   # [B, 3D]
        weights = self.reliability(cat)                                  # [B, 3]
        fused = None
        for i, b in enumerate(self.branch_names):
            term = weights[:, i:i + 1] * normed[b]
            fused = term if fused is None else fused + term              # [B, D]
        return fused, weights

    def _compute_fused_logits(self, fused, targets=None):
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
        """Train helper returning (fused_logits, fused, weights, branch_logits, embs)."""
        branch_logits, embs = self._branch_outputs(x)
        fused, weights = self._fuse(embs)
        if not self.training:
            return {"fused": fused, "weights": weights, "embs": embs}
        return self._compute_fused_logits(fused, targets=targets), fused, weights, branch_logits, embs

    def forward(self, x, targets=None):
        """
        Train mode -> (fused_logits [B,C], fused [B,D], weights [B,3]).
        Eval  mode -> dict{fused [B,D], weights [B,3], embs {branch:[B,D]}}.
        """
        _, embs = self._branch_outputs(x)
        fused, weights = self._fuse(embs)

        if not self.training:
            return {"fused": fused, "weights": weights, "embs": embs}
        return self._compute_fused_logits(fused, targets=targets), fused, weights

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def build_reliability(cfg, num_classes):
    """Build a fresh MGN (weights loaded by the caller) wrapped by the estimator."""
    mgn = build_mgn(cfg, num_classes)
    m = cfg.get("model", {})
    return ReliabilityMGN(
        mgn, num_classes,
        hidden=m.get("rel_hidden", 128),
        freeze_backbone=m.get("freeze_backbone", True),
        fused_logit_scale=m.get("fused_logit_scale", 1.0),
        cosface_margin=m.get("cosface_margin", 0.0),
    )
