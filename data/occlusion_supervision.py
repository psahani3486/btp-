"""Synthetic occlusion generator with analytical branch survival target weights."""

import math
import random

import torch

def _sample_box(H, W, min_area, max_area, aspect_range=(0.5, 2.0), max_attempts=100):
    """Sample `(top, left, h, w)` within image bounds for the target area fraction."""
    area = H * W
    for _ in range(max_attempts):
        target = random.uniform(min_area, max_area) * area
        aspect = random.uniform(*aspect_range)
        h = int(round(math.sqrt(target * aspect)))
        w = int(round(math.sqrt(target / aspect)))
        if 0 < w < W and 0 < h < H:
            top = random.randint(0, H - h)
            left = random.randint(0, W - w)
            return top, left, h, w
    return None

def _fill_box(img, box, fill, mean, std):
    """Overwrite `box` region in normalized tensor `img` with the chosen fill pattern."""
    top, left, h, w = box
    C = img.shape[0]
    if fill == "random":
        img[:, top:top + h, left:left + w] = torch.randn(C, h, w)
    elif fill == "black":
        for c in range(C):
            m = mean[c] if mean is not None else 0.0
            s = std[c] if std is not None else 1.0
            img[c, top:top + h, left:left + w] = (0.0 - m) / s
    else:
        img[:, top:top + h, left:left + w] = 0.0
    return img

def _overlap_frac(box, r0, r1, c0, c1):
    """Fraction of cell `[r0:r1, c0:c1]` covered by `box`."""
    top, left, h, w = box
    b_r0, b_r1, b_c0, b_c1 = top, top + h, left, left + w
    inter_r = max(0, min(r1, b_r1) - max(r0, b_r0))
    inter_c = max(0, min(c1, b_c1) - max(c0, b_c0))
    sub_area = (r1 - r0) * (c1 - c0)
    if sub_area <= 0:
        return 0.0
    return (inter_r * inter_c) / sub_area

def target_reliability(box, H, W, num_stripes=4, fine_grid=(4, 2)):
    """Compute normalized `[global, local, fine]` reliability targets from box overlap."""
    if box is None:
        return torch.full((3,), 1.0 / 3.0)

    def survival(cells):

        vals = [(1.0 - _overlap_frac(box, *cell)) ** 2 for cell in cells]
        return sum(vals) / len(vals)

    g_cells = [(0, H, 0, W)]

    l_cells = [(int(i * H / num_stripes), int((i + 1) * H / num_stripes), 0, W)
               for i in range(num_stripes)]

    rows, cols = fine_grid
    f_cells = [(int(r * H / rows), int((r + 1) * H / rows),
                int(c * W / cols), int((c + 1) * W / cols))
               for r in range(rows) for c in range(cols)]

    s = torch.tensor([survival(g_cells), survival(l_cells), survival(f_cells)])
    total = s.sum()
    if total <= 0:
        return torch.full((3,), 1.0 / 3.0)
    return s / total

class OcclusionSupervisor:
    """Applies synthetic occlusion and returns `(occluded_img, target_reliability)`."""

    def __init__(self, p=0.5, min_area=0.05, max_area=0.5, fill="mean",
                 mean=None, std=None, num_stripes=4, fine_grid=(4, 2),
                 aspect_range=(0.5, 2.0)):
        self.p = p
        self.min_area = min_area
        self.max_area = max_area
        self.fill = fill
        self.mean = mean
        self.std = std
        self.num_stripes = num_stripes
        self.fine_grid = tuple(fine_grid)
        self.aspect_range = aspect_range

    def __call__(self, img):
        _, H, W = img.shape
        box = None
        if self.max_area > 0.0 and random.random() <= self.p:
            box = _sample_box(H, W, self.min_area, self.max_area, self.aspect_range)
            if box is not None:
                img = _fill_box(img, box, self.fill, self.mean, self.std)
        target = target_reliability(box, H, W, self.num_stripes, self.fine_grid)
        return img, target
