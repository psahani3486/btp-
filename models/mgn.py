"""
Multi-Granular Network (Phase 4).

From a single shared ResNet50 feature map M [B, 2048, 16, 8], we extract three
feature granularities, each collapsed to a common `embed_dim` (default 512) so
they live in the same space and can be fused by a weighted sum later (Phase 5):

    GLOBAL : GAP(M)                       -> 1 vector   (whole body, coarsest)
    LOCAL  : 4 horizontal stripes -> concat -> 1 vector (head/torso/legs bands)
    FINE   : 4x2 = 8 patch grid   -> concat -> 1 vector (adds left/right detail)

Why three granularities: under occlusion, different granularities survive to
different degrees. A whole-body (global) vector is corrupted the moment any part
is hidden; smaller regions (local/fine) can stay clean if they fall on a visible
body part. Extracting all three is the prerequisite for later *choosing* which to
trust (the adaptive-reliability contribution).

Each granularity has its OWN BN + identity classifier so it is independently
discriminative; this makes the test-time A/B/C fusion ablation fair.

Shapes (input 256x128 -> M is [B, 2048, 16, 8]):
    global : GAP -> [B, 2048] -> Linear -> BN -> [B, 512]
    local  : AdaptiveAvgPool((4,1)) -> [B, 2048*4=8192]  -> Linear -> BN -> [B, 512]
    fine   : AdaptiveAvgPool((4,2)) -> [B, 2048*8=16384] -> Linear -> BN -> [B, 512]
"""

import torch
import torch.nn as nn

from .backbone import _build_resnet50, _weights_init_classifier, _weights_init_bn


def _make_branch(in_dim, embed_dim):
    """reduce -> BN embedding block used by each granularity."""
    reduce = nn.Linear(in_dim, embed_dim)
    nn.init.kaiming_normal_(reduce.weight, mode="fan_out")
    nn.init.constant_(reduce.bias, 0.0)
    bn = nn.BatchNorm1d(embed_dim)
    bn.apply(_weights_init_bn)
    return reduce, bn


class MultiGranularNet(nn.Module):
    def __init__(self, num_classes, last_stride=1, pretrained=True,
                 embed_dim=512, num_stripes=4, fine_grid=(4, 2)):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_stripes = num_stripes
        self.fine_grid = tuple(fine_grid)
        self.branch_names = ["global", "local", "fine"]

        resnet = _build_resnet50(last_stride=last_stride, pretrained=pretrained)
        self.base = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )

        C = 2048
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.local_pool = nn.AdaptiveAvgPool2d((num_stripes, 1))
        self.fine_pool = nn.AdaptiveAvgPool2d(self.fine_grid)

        # per-granularity reduce+BN
        self.reduce_g, self.bn_g = _make_branch(C, embed_dim)
        self.reduce_l, self.bn_l = _make_branch(C * num_stripes, embed_dim)
        self.reduce_f, self.bn_f = _make_branch(C * self.fine_grid[0] * self.fine_grid[1], embed_dim)

        # per-granularity identity classifiers
        self.cls_g = nn.Linear(embed_dim, num_classes)
        self.cls_l = nn.Linear(embed_dim, num_classes)
        self.cls_f = nn.Linear(embed_dim, num_classes)
        for c in (self.cls_g, self.cls_l, self.cls_f):
            c.apply(_weights_init_classifier)

    def forward(self, x):
        """
        Train mode -> (logits_dict, embeddings_dict), keyed by branch name.
        Eval  mode -> embeddings_dict only (the retrieval features).
        """
        M = self.base(x)                                   # [B, 2048, 16, 8]

        g = self.gap(M).flatten(1)                         # [B, 2048]
        eg = self.bn_g(self.reduce_g(g))                   # [B, 512]

        s = self.local_pool(M).flatten(1)                  # [B, 2048*4]
        el = self.bn_l(self.reduce_l(s))                   # [B, 512]

        p = self.fine_pool(M).flatten(1)                   # [B, 2048*8]
        ef = self.bn_f(self.reduce_f(p))                   # [B, 512]

        embs = {"global": eg, "local": el, "fine": ef}
        if not self.training:
            return embs

        logits = {"global": self.cls_g(eg),
                  "local": self.cls_l(el),
                  "fine": self.cls_f(ef)}
        return logits, embs


def build_mgn(cfg, num_classes):
    m = cfg.get("model", {})
    return MultiGranularNet(
        num_classes=num_classes,
        last_stride=m.get("last_stride", 1),
        pretrained=m.get("pretrained", True),
        embed_dim=m.get("embed_dim", 512),
        num_stripes=m.get("num_stripes", 4),
        fine_grid=tuple(m.get("fine_grid", (4, 2))),
    )
