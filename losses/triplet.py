"""
Batch-hard triplet loss (Hermans et al., 2017).

Idea: pull images of the SAME identity closer and push DIFFERENT identities
apart in the embedding space. For each sample in the batch (the "anchor"):

    hardest positive = the SAME-identity image that is FARTHEST away.
    hardest negative = the DIFFERENT-identity image that is CLOSEST.

    loss = mean( max(0, margin + d(anchor, hardest_pos) - d(anchor, hardest_neg)) )

Mining the *hardest* pos/neg inside each batch focuses training on the most
informative, most-violating triplets, which is far more effective than random
triplets. Requires PK-sampled batches (see data/sampler.py) so every anchor has
at least one positive.

`soft_margin=True` replaces the fixed margin hinge with softplus (the
"soft-margin" variant), which removes the need to tune the margin.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def euclidean_dist(x, y):
    """Pairwise Euclidean distance between rows of x [m,d] and y [n,d] -> [m,n]."""
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(x, y.t(), beta=1, alpha=-2)
    dist = dist.clamp(min=1e-12).sqrt()      # numerical stability
    return dist


class TripletLoss(nn.Module):
    def __init__(self, margin=0.3, soft_margin=False):
        super().__init__()
        self.margin = margin
        self.soft_margin = soft_margin
        if not soft_margin:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, features, labels):
        """
        features : [B, d]  embeddings (use the metric feature, e.g. global feat).
        labels   : [B]     identity labels.
        """
        dist = euclidean_dist(features, features)          # [B, B]
        B = dist.size(0)

        # Boolean masks of same / different identity.
        labels = labels.view(B, 1)
        is_pos = labels.eq(labels.t())                     # [B, B] same id
        is_neg = ~is_pos

        # Hardest positive: farthest same-id sample (max over positives).
        # Hardest negative: closest different-id sample (min over negatives).
        dist_ap = (dist * is_pos.float()).max(dim=1)[0]
        # for negatives, push non-negatives to +inf so they are not selected
        dist_an = (dist + is_pos.float() * 1e12).min(dim=1)[0]

        if self.soft_margin:
            loss = F.softplus(dist_ap - dist_an).mean()
        else:
            # MarginRankingLoss(an, ap, y=1) = max(0, -1*(an-ap) + margin)
            y = torch.ones_like(dist_an)
            loss = self.ranking_loss(dist_an, dist_ap, y)
        return loss


def build_triplet_loss(cfg):
    t = cfg.get("loss", {})
    return TripletLoss(
        margin=t.get("triplet_margin", 0.3),
        soft_margin=t.get("triplet_soft_margin", False),
    )
