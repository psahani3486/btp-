"""
Domain Generalizable Person Re-ID Model (Phase 6).

Combines the Multi-Granular Adaptive Reliability model (Phase 5) with an
adversarial Domain Discriminator connected via a Gradient Reversal Layer (GRL).

Architecture:
    Input Image
        -> Multi-Granular Backbone (Frozen / Fine-tuned)
        -> [Global, Local, Fine] Embeddings
        -> Adaptive Reliability Estimator -> Softmax weights R
        -> Reliability-Fused Feature F (512-d)
             ├── Identity Classifier -> Re-ID logits (Minimizes CE + Triplet)
             └── GRL(alpha) -> Domain Discriminator -> Domain/Camera logits
                                (Adversarial learning forces domain-invariance)
"""

import math
import torch
import torch.nn as nn
from .reliability import ReliabilityMGN, build_reliability


def compute_grl_alpha(progress: float, max_alpha: float = 1.0) -> float:
    """DANN progressive schedule (Ganin & Lempitsky, ICML 2015): 0 -> max_alpha."""
    p = min(max(float(progress), 0.0), 1.0)
    return float(max_alpha * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, targets=None):
        return GradientReversalFunction.apply(x, self.alpha)


class DomainDiscriminator(nn.Module):
    """
    MLP discriminator that predicts the camera / domain from the fused feature.
    """
    def __init__(self, in_dim=512, hidden_dim=256, num_domains=6, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, x, targets=None):
        return self.net(x)


class DomainGeneralizableModel(nn.Module):
    """
    Wraps a ReliabilityMGN with an adversarial Domain Discriminator.
    """
    def __init__(self, reliability_mgn: ReliabilityMGN, num_domains=6,
                 hidden_dim=256, alpha=1.0, dropout=0.5):
        super().__init__()
        self.reliability_mgn = reliability_mgn
        self.branch_names = reliability_mgn.branch_names
        self.embed_dim = reliability_mgn.embed_dim
        self.num_domains = num_domains
        self.grl = GradientReversalLayer(alpha=alpha)
        self.domain_discriminator = DomainDiscriminator(
            in_dim=self.embed_dim,
            hidden_dim=hidden_dim,
            num_domains=num_domains,
            dropout=dropout,
        )

    def set_grl_alpha(self, alpha):
        self.grl.alpha = alpha

    def forward(self, x, targets=None):
        """
        Train mode:
            returns dict with:
                'fused_logits': ID classification logits
                'fused_feature': fused embedding F
                'domain_logits': domain classification logits after GRL
                'weights': reliability weights R [B, 3]
                'branch_logits': per-branch logits dict (or None if backbone frozen)
                'embs': branch embeddings dict
        Eval mode:
            returns dict{'fused': fused_feature, 'weights': R, 'embs': embs}
        """
        if not self.training:
            return self.reliability_mgn(x)

        fused_logits, fused_feature, weights, branch_logits, embs = (
            self.reliability_mgn.forward_detailed(x, targets=targets)
        )
        rev_feature = self.grl(fused_feature)
        domain_logits = self.domain_discriminator(rev_feature)

        return {
            "fused_logits": fused_logits,
            "fused_feature": fused_feature,
            "domain_logits": domain_logits,
            "weights": weights,
            "branch_logits": branch_logits,
            "embs": embs,
        }


def build_domain_model(cfg, num_classes):
    rel_mgn = build_reliability(cfg, num_classes)
    m_cfg = cfg.get("domain_model", {})
    num_domains = m_cfg.get("num_domains", 6)
    hidden_dim = m_cfg.get("hidden_dim", 256)
    alpha = m_cfg.get("alpha", 1.0)
    dropout = m_cfg.get("dropout", 0.5)
    return DomainGeneralizableModel(
        reliability_mgn=rel_mgn,
        num_domains=num_domains,
        hidden_dim=hidden_dim,
        alpha=alpha,
        dropout=dropout,
    )

