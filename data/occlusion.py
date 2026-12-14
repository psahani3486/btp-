"""Synthetic rectangular occlusion transform and standard severity buckets."""

import math
import random

import torch

class RectangleOcclusion:
    """Applies a random rectangular occlusion patch to normalized image tensors."""

    def __init__(self, min_area, max_area, fill="mean",
                 aspect_range=(0.5, 2.0), mean=None, std=None,
                 p=1.0, max_attempts=100):
        self.min_area = min_area
        self.max_area = max_area
        self.fill = fill
        self.aspect_range = aspect_range
        self.mean = mean
        self.std = std
        self.p = p
        self.max_attempts = max_attempts

    def _fill_value(self, img, top, left, h, w):
        """Fill the occluded rectangle using random noise, black, or ImageNet mean (0)."""
        C = img.shape[0]
        if self.fill == "random":
            img[:, top:top + h, left:left + w] = torch.randn(C, h, w)
        elif self.fill == "black":

            for c in range(C):
                m = self.mean[c] if self.mean is not None else 0.0
                s = self.std[c] if self.std is not None else 1.0
                img[c, top:top + h, left:left + w] = (0.0 - m) / s
        else:
            img[:, top:top + h, left:left + w] = 0.0
        return img

    def __call__(self, img):
        """Occlude a random rectangle in `img` (C, H, W) with probability `self.p`."""
        if self.max_area <= 0.0 or random.random() > self.p:
            return img

        _, H, W = img.shape
        area = H * W
        for _ in range(self.max_attempts):
            target = random.uniform(self.min_area, self.max_area) * area
            aspect = random.uniform(*self.aspect_range)
            h = int(round(math.sqrt(target * aspect)))
            w = int(round(math.sqrt(target / aspect)))
            if 0 < w < W and 0 < h < H:
                top = random.randint(0, H - h)
                left = random.randint(0, W - w)
                return self._fill_value(img, top, left, h, w)

        return img

SEVERITY_BUCKETS = [
    ("clean",   0.0, 0.0),
    ("0-10%",   0.0, 0.1),
    ("10-30%",  0.1, 0.3),
    ("30-50%",  0.3, 0.5),
    ("50-70%",  0.5, 0.7),
]
