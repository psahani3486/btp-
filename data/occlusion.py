"""
Synthetic rectangular occlusion (Phase 3).

This is a CONTROLLED occlusion simulator, not a photo-realistic one. Its job is
to remove a chosen fraction of a person image so we can measure how Re-ID
performance degrades as occlusion increases.

The transform operates on a NORMALISED CHW tensor (i.e. applied after
ToTensor + Normalize) and blanks out a randomly placed rectangle whose area is a
controlled fraction of the image. "Severity" = fraction of the image area
covered.

Fill options (what the occluded region is replaced with):
  * 'mean'   : 0.0 in normalised space == the dataset mean colour (neutral grey).
  * 'black'  : raw pixel 0 -> (0 - mean)/std per channel.
  * 'random' : random Gaussian noise (like Random Erasing).

Area is matched accurately by re-sampling the rectangle shape until it fits
inside the image (same strategy as Random Erasing), so the requested severity
range is faithfully realised.
"""

import math
import random

import torch


class RectangleOcclusion:
    def __init__(self, min_area, max_area, fill="mean",
                 aspect_range=(0.5, 2.0), mean=None, std=None,
                 p=1.0, max_attempts=100):
        """
        Args:
            min_area, max_area : occlusion area as a FRACTION of image area
                                 (e.g. 0.3, 0.5 for the 30-50% bucket).
                                 min_area == max_area == 0 disables occlusion.
            fill               : 'mean' | 'black' | 'random'.
            aspect_range       : (min, max) height/width ratio of the rectangle.
            mean, std          : normalisation constants (needed for 'black').
            p                  : probability of applying occlusion to an image.
            max_attempts       : re-sampling tries to fit the rectangle.
        """
        self.min_area = min_area
        self.max_area = max_area
        self.fill = fill
        self.aspect_range = aspect_range
        self.mean = mean
        self.std = std
        self.p = p
        self.max_attempts = max_attempts

    def _fill_value(self, img, top, left, h, w):
        C = img.shape[0]
        if self.fill == "random":
            img[:, top:top + h, left:left + w] = torch.randn(C, h, w)
        elif self.fill == "black":
            # raw pixel 0 in normalised space, per channel.
            for c in range(C):
                m = self.mean[c] if self.mean is not None else 0.0
                s = self.std[c] if self.std is not None else 1.0
                img[c, top:top + h, left:left + w] = (0.0 - m) / s
        else:  # 'mean' -> neutral grey == 0 in normalised space
            img[:, top:top + h, left:left + w] = 0.0
        return img

    def __call__(self, img):
        # No-op bucket (clean reference) or probability miss.
        if self.max_area <= 0.0 or random.random() > self.p:
            return img

        C, H, W = img.shape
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
        # Could not fit a rectangle in max_attempts; return unchanged.
        return img


# Standard severity buckets used in the Phase-3 experiment.
# (label, min_fraction, max_fraction)
SEVERITY_BUCKETS = [
    ("clean",   0.0, 0.0),
    ("0-10%",   0.0, 0.1),
    ("10-30%",  0.1, 0.3),
    ("30-50%",  0.3, 0.5),
    ("50-70%",  0.5, 0.7),
]
