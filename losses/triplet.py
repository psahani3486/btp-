"""Batch-hard triplet loss and pairwise Euclidean distance helper."""

import torch
"""Batch-hard triplet loss and pairwise Euclidean distance helper."""

import torch.nn as nn
"""Batch-hard triplet loss and pairwise Euclidean distance helper."""

import torch.nn.functional as F

def euclidean_dist(x, y):
    """Compute pairwise Euclidean distance matrix of shape (M, N) from `x` (M, D) and `y` (N, D)."""
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(x, y.t(), beta=1, alpha=-2)
    dist = dist.clamp(min=1e-12).sqrt()
    return dist

class TripletLoss(nn.Module):
    """Batch-hard triplet loss mining hardest positive and negative per anchor in a PK batch."""

    def __init__(self, margin=0.3, soft_margin=False):
        super().__init__()
        self.margin = margin
        self.soft_margin = soft_margin
        if not soft_margin:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, features, labels):
        """Compute batch-hard triplet loss over `features` (B, D) and `labels` (B,)."""
        dist = euclidean_dist(features, features)
        B = dist.size(0)

        labels = labels.view(B, 1)
        is_pos = labels.eq(labels.t())

        dist_ap = (dist * is_pos.float()).max(dim=1)[0]

        dist_an = (dist + is_pos.float() * 1e12).min(dim=1)[0]

        if self.soft_margin:
            loss = F.softplus(dist_ap - dist_an).mean()
        else:

            y = torch.ones_like(dist_an)
            loss = self.ranking_loss(dist_an, dist_ap, y)
        return loss

def build_triplet_loss(cfg):
    """Instantiate `TripletLoss` from config."""
    t = cfg.get("loss", {})
    return TripletLoss(
        margin=t.get("triplet_margin", 0.3),
        soft_margin=t.get("triplet_soft_margin", False),
    )
