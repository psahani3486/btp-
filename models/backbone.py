"""
ResNet50 Re-ID baseline model (Phase 1).

Architecture (this is the whole model for Phase 1 — deliberately simple):

    image [B, 3, 256, 128]
        -> ResNet50 backbone           -> feature map [B, 2048, 16, 8]
        -> Global Average Pooling (GAP) -> global feature g [B, 2048]
        -> (optional BNNeck)            -> feat [B, 2048]
        -> Linear classifier            -> logits [B, num_classes]

Why GAP: it collapses every spatial location of each of the 2048 channels into
a single number, giving one compact 2048-d vector that summarises the whole
person. That vector is what we compare between query and gallery at test time.

Two standard, config-toggleable choices:
  * last_stride=1 : ResNet50 normally halves the feature map 5 times. We disable
    the last halving so layer4 outputs 16x8 instead of 8x4. A finer feature map
    consistently helps Re-ID and costs almost nothing. (Sun et al., Luo et al.)
  * BNNeck        : a BatchNorm1d between the feature and the classifier. It
    improves the ID baseline and cleanly separates the metric-learning feature
    (before BN) from the classification feature (after BN) — useful once triplet
    loss arrives in Phase 2. Default OFF here to keep the first baseline pure.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

from .ibn_resnet import resnet50_ibn_a


def _build_resnet50(last_stride=1, pretrained=True, backbone_type="resnet50"):
    """Create an ImageNet-pretrained ResNet50 or ResNet50-IBN-a backbone."""
    if backbone_type == "resnet50_ibn_a":
        return resnet50_ibn_a(last_stride=last_stride, pretrained=pretrained)
    if backbone_type != "resnet50":
        raise ValueError(f"[backbone] Unknown backbone_type '{backbone_type}'. "
                         f"Use 'resnet50' or 'resnet50_ibn_a'.")

    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    resnet = resnet50(weights=weights)

    if last_stride == 1:
        # layer4's first block downsamples with stride 2 in two places; set both
        # to 1 so the spatial resolution is preserved through layer4.
        resnet.layer4[0].conv2.stride = (1, 1)
        resnet.layer4[0].downsample[0].stride = (1, 1)

    return resnet


def _weights_init_classifier(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


def _weights_init_bn(m):
    if isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)


class ResNet50Baseline(nn.Module):
    def __init__(self, num_classes, last_stride=1, pretrained=True,
                 use_bnneck=False, backbone_type="resnet50"):
        super().__init__()
        self.num_classes = num_classes
        self.use_bnneck = use_bnneck
        self.feat_dim = 2048

        resnet = _build_resnet50(last_stride=last_stride, pretrained=pretrained,
                                 backbone_type=backbone_type)
        # Everything up to (but not including) the original avgpool/fc.
        self.base = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )
        self.gap = nn.AdaptiveAvgPool2d(1)

        if use_bnneck:
            self.bottleneck = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck.bias.requires_grad_(False)   # BNNeck: no bias
            self.bottleneck.apply(_weights_init_bn)
            self.classifier = nn.Linear(self.feat_dim, num_classes, bias=False)
        else:
            self.bottleneck = None
            self.classifier = nn.Linear(self.feat_dim, num_classes)

        self.classifier.apply(_weights_init_classifier)

    def forward(self, x):
        """
        Train mode  -> returns (logits, global_feat).
                       logits drive the ID loss; global_feat is returned for
                       future phases (e.g. triplet) but unused in Phase 1.
        Eval  mode  -> returns the retrieval feature only.
                       (BNNeck feature if enabled, else the raw GAP feature.)
        """
        feat_map = self.base(x)                 # [B, 2048, 16, 8]
        global_feat = self.gap(feat_map).flatten(1)   # [B, 2048]

        if self.use_bnneck:
            feat = self.bottleneck(global_feat)       # [B, 2048]
        else:
            feat = global_feat

        if not self.training:
            return feat

        logits = self.classifier(feat)          # [B, num_classes]
        return logits, global_feat


def build_model(cfg, num_classes):
    """Build the Phase-1 model from a config dict."""
    m = cfg.get("model", {})
    return ResNet50Baseline(
        num_classes=num_classes,
        last_stride=m.get("last_stride", 1),
        pretrained=m.get("pretrained", True),
        use_bnneck=m.get("use_bnneck", False),
        backbone_type=m.get("backbone_type", "resnet50"),
    )
