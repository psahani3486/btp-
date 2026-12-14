"""Multi-Granular Network (MGN) with global, stripe-local, and fine-grid branches."""

import torch
"""Multi-Granular Network (MGN) with global, stripe-local, and fine-grid branches."""

import torch.nn as nn
"""Multi-Granular Network (MGN) with global, stripe-local, and fine-grid branches."""

import torch.nn.functional as F

from .backbone import _build_resnet50, _weights_init_classifier, _weights_init_bn
from .mixstyle import MixStyle

class AdaptiveGeM2d(nn.Module):
    """Generalized Mean Pooling (GeM) with a learnable exponent `p`."""

    def __init__(self, output_size=(1, 1), p=3.0, eps=1e-6):
        super().__init__()
        self.output_size = output_size
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = float(eps)

    def forward(self, x):
        """Pool spatial feature map `x` in float32 for numerical stability."""
        p = self.p.clamp(min=1.0, max=6.0)
        pooled = F.adaptive_avg_pool2d(
            x.float().clamp(min=self.eps).pow(p), self.output_size
        ).pow(1.0 / p)
        return pooled.to(dtype=x.dtype)

def _make_branch(in_dim, embed_dim):
    """Create a linear projection + BatchNorm1d reduction head for one branch."""
    reduce = nn.Linear(in_dim, embed_dim)
    nn.init.kaiming_normal_(reduce.weight, mode="fan_out")
    nn.init.constant_(reduce.bias, 0.0)
    bn = nn.BatchNorm1d(embed_dim)
    bn.apply(_weights_init_bn)
    return reduce, bn

class MultiGranularNet(nn.Module):
    """Phase 4+ multi-granular Re-ID backbone producing global, local, and fine embeddings."""

    def __init__(self, num_classes, last_stride=1, pretrained=True,
                 embed_dim=512, num_stripes=4, fine_grid=(4, 2),
                 backbone_type="resnet50", use_mixstyle=False,
                 mixstyle_p=0.5, mixstyle_alpha=0.1,
                 use_gem=False, gem_p=3.0):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_stripes = num_stripes
        self.fine_grid = tuple(fine_grid)
        self.branch_names = ["global", "local", "fine"]

        resnet = _build_resnet50(last_stride=last_stride, pretrained=pretrained,
                                 backbone_type=backbone_type)
        if use_mixstyle:
            self.base = nn.Sequential(
                resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                resnet.layer1, MixStyle(p=mixstyle_p, alpha=mixstyle_alpha),
                resnet.layer2, MixStyle(p=mixstyle_p, alpha=mixstyle_alpha),
                resnet.layer3, resnet.layer4,
            )
        else:
            self.base = nn.Sequential(
                resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
            )

        C = 2048
        if use_gem:
            self.gap = AdaptiveGeM2d((1, 1), p=gem_p)
            self.local_pool = AdaptiveGeM2d((num_stripes, 1), p=gem_p)
            self.fine_pool = AdaptiveGeM2d(self.fine_grid, p=gem_p)
        else:
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.local_pool = nn.AdaptiveAvgPool2d((num_stripes, 1))
            self.fine_pool = nn.AdaptiveAvgPool2d(self.fine_grid)

        self.reduce_g, self.bn_g = _make_branch(C, embed_dim)
        self.reduce_l, self.bn_l = _make_branch(C * num_stripes, embed_dim)
        self.reduce_f, self.bn_f = _make_branch(C * self.fine_grid[0] * self.fine_grid[1], embed_dim)

        self.cls_g = nn.Linear(embed_dim, num_classes)
        self.cls_l = nn.Linear(embed_dim, num_classes)
        self.cls_f = nn.Linear(embed_dim, num_classes)
        for c in (self.cls_g, self.cls_l, self.cls_f):
            c.apply(_weights_init_classifier)

    def forward(self, x):
        """Extract branch embeddings; also return per-branch logits while training."""
        M = self.base(x)

        # Global silhouette branch (1x1)
        g = self.gap(M).flatten(1)
        eg = self.bn_g(self.reduce_g(g))

        # Horizontal stripe local branch (num_stripes x 1)
        s = self.local_pool(M).flatten(1)
        el = self.bn_l(self.reduce_l(s))

        # Fine-grained spatial grid branch (fine_grid[0] x fine_grid[1])
        p = self.fine_pool(M).flatten(1)
        ef = self.bn_f(self.reduce_f(p))

        embs = {"global": eg, "local": el, "fine": ef}
        if not self.training:
            return embs

        logits = {"global": self.cls_g(eg),
                  "local": self.cls_l(el),
                  "fine": self.cls_f(ef)}
        return logits, embs

def build_mgn(cfg, num_classes):
    """Instantiate `MultiGranularNet` from config."""
    m = cfg.get("model", {})
    return MultiGranularNet(
        num_classes=num_classes,
        last_stride=m.get("last_stride", 1),
        pretrained=m.get("pretrained", True),
        embed_dim=m.get("embed_dim", 512),
        num_stripes=m.get("num_stripes", 4),
        fine_grid=tuple(m.get("fine_grid", (4, 2))),
        backbone_type=m.get("backbone_type", "resnet50"),
        use_mixstyle=m.get("use_mixstyle", False),
        mixstyle_p=m.get("mixstyle_p", 0.5),
        mixstyle_alpha=m.get("mixstyle_alpha", 0.1),
        use_gem=m.get("use_gem", False),
        gem_p=m.get("gem_p", 3.0),
    )
