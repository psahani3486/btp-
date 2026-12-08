"""
ResNet50-IBN-a backbone (Pan et al., ECCV 2018) for Domain-Generalizable Re-ID.

Replaces the first BatchNorm (bn1) in Bottleneck blocks of layer1..layer3 with
Instance-Batch Normalization (IBN): half the channels use InstanceNorm2d (removing
camera-specific contrast, lighting, and color style), while the other half keep
BatchNorm2d (preserving discriminative identity content). layer4 remains pure BN.
"""

import math
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class IBN(nn.Module):
    """Split channels 50/50 between InstanceNorm2d and BatchNorm2d."""

    def __init__(self, planes, ratio=0.5):
        super().__init__()
        self.half = int(planes * ratio)
        self.IN = nn.InstanceNorm2d(self.half, affine=True)
        self.BN = nn.BatchNorm2d(planes - self.half)

    def forward(self, x):
        split = torch.split(x, [self.half, x.size(1) - self.half], dim=1)
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())
        return torch.cat((out1, out2), dim=1)


class IBNBottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, ibn=False):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = IBN(planes) if ibn else nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1,
                               bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        return self.relu(out)


class ResNetIBN(nn.Module):
    def __init__(self, layers=(3, 4, 6, 3), last_stride=1):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0], stride=1, ibn=True)
        self.layer2 = self._make_layer(128, layers[1], stride=2, ibn=True)
        self.layer3 = self._make_layer(256, layers[2], stride=2, ibn=True)
        self.layer4 = self._make_layer(512, layers[3], stride=last_stride, ibn=False)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    m.weight.data.fill_(1.0)
                if m.bias is not None:
                    m.bias.data.zero_()

    def _make_layer(self, planes, blocks, stride=1, ibn=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * IBNBottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * IBNBottleneck.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * IBNBottleneck.expansion),
            )
        layers = [IBNBottleneck(self.inplanes, planes, stride, downsample, ibn=ibn)]
        self.inplanes = planes * IBNBottleneck.expansion
        for _ in range(1, blocks):
            layers.append(IBNBottleneck(self.inplanes, planes, ibn=ibn))
        return nn.Sequential(*layers)


def _load_imagenet_into_ibn(ibn_model):
    """Map standard ImageNet ResNet-50 weights cleanly into ResNet50-IBN-a."""
    src_sd = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).state_dict()
    dst_sd = ibn_model.state_dict()

    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v)

    # Split layer1..layer3 bn1 tensors into IN (first half) + BN (second half)
    for layer_name in ("layer1", "layer2", "layer3"):
        layer = getattr(ibn_model, layer_name)
        for idx, block in enumerate(layer):
            prefix = f"{layer_name}.{idx}.bn1"
            half = block.bn1.half
            with torch.no_grad():
                block.bn1.IN.weight.copy_(src_sd[f"{prefix}.weight"][:half])
                block.bn1.IN.bias.copy_(src_sd[f"{prefix}.bias"][:half])
                block.bn1.BN.weight.copy_(src_sd[f"{prefix}.weight"][half:])
                block.bn1.BN.bias.copy_(src_sd[f"{prefix}.bias"][half:])
                block.bn1.BN.running_mean.copy_(src_sd[f"{prefix}.running_mean"][half:])
                block.bn1.BN.running_var.copy_(src_sd[f"{prefix}.running_var"][half:])


def resnet50_ibn_a(last_stride=1, pretrained=True):
    """Build ResNet50-IBN-a with optional ImageNet weight transfer."""
    model = ResNetIBN(layers=(3, 4, 6, 3), last_stride=last_stride)
    if pretrained:
        _load_imagenet_into_ibn(model)
    return model
