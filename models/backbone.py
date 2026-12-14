"""ResNet-50 backbone builder, weight initializers, and Phase 1/2 baseline model."""

import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

from .ibn_resnet import resnet50_ibn_a

def _build_resnet50(last_stride=1, pretrained=True, backbone_type="resnet50"):
    """Build a ResNet-50 or ResNet-50-IBN-a backbone with configurable `last_stride`."""

    if backbone_type == "resnet50_ibn_a":
        return resnet50_ibn_a(last_stride=last_stride, pretrained=pretrained)
    if backbone_type != "resnet50":
        raise ValueError(f"[backbone] Unknown backbone_type '{backbone_type}'. "
                         f"Use 'resnet50' or 'resnet50_ibn_a'.")

    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    resnet = resnet50(weights=weights)

    if last_stride == 1:
        # Preserve higher spatial resolution (e.g., 16x8 for 256x128) in the final stage.
        resnet.layer4[0].conv2.stride = (1, 1)
        resnet.layer4[0].downsample[0].stride = (1, 1)

    return resnet

def _weights_init_classifier(m):
    """Initialize linear classifier layers with small Gaussian weights."""
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)

def _weights_init_bn(m):
    """Initialize BatchNorm1d scale to 1 and shift to 0."""
    if isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)

class ResNet50Baseline(nn.Module):
    """Phase 1/2 global Re-ID baseline with optional BNNeck."""

    def __init__(self, num_classes, last_stride=1, pretrained=True,
                 use_bnneck=False, backbone_type="resnet50"):
        super().__init__()
        self.num_classes = num_classes
        self.use_bnneck = use_bnneck
        self.feat_dim = 2048

        resnet = _build_resnet50(last_stride=last_stride, pretrained=pretrained,
                                 backbone_type=backbone_type)

        self.base = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )
        self.gap = nn.AdaptiveAvgPool2d(1)

        if use_bnneck:
            self.bottleneck = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck.bias.requires_grad_(False)
            self.bottleneck.apply(_weights_init_bn)
            self.classifier = nn.Linear(self.feat_dim, num_classes, bias=False)
        else:
            self.bottleneck = None
            self.classifier = nn.Linear(self.feat_dim, num_classes)

        self.classifier.apply(_weights_init_classifier)

    def forward(self, x):
        """Return `(logits, global_feat)` during training, or `feat` during eval."""
        feat_map = self.base(x)
        global_feat = self.gap(feat_map).flatten(1)

        if self.use_bnneck:
            feat = self.bottleneck(global_feat)
        else:
            feat = global_feat

        if not self.training:
            return feat

        logits = self.classifier(feat)
        return logits, global_feat

def build_model(cfg, num_classes):
    """Build `ResNet50Baseline` from config."""
    m = cfg.get("model", {})
    return ResNet50Baseline(
        num_classes=num_classes,
        last_stride=m.get("last_stride", 1),
        pretrained=m.get("pretrained", True),
        use_bnneck=m.get("use_bnneck", False),
        backbone_type=m.get("backbone_type", "resnet50"),
    )
