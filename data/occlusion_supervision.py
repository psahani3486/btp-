"""
Train-time reliability SUPERVISION from the known synthetic occlusion (Phase 5
attempt 3).

Attempts 1-2 showed that an embeddings-only gate trained on the task loss alone
never learns occlusion-aware reliability (it collapses, or -- with load-balance --
spreads but stays constant + noisy). The fix: at TRAIN time we generate the
occlusion ourselves, so we know exactly which region is corrupted. From that we
build a target reliability vector and teach the gate to match it. At TEST time
the gate still consumes embeddings only (no occlusion info) -- the honest
"no labels at inference" claim is preserved.

Target design -- a "survival" score per branch
-----------------------------------------------
Each branch pools the feature map over sub-regions:
    global : 1 region  (whole body)
    local  : `num_stripes` horizontal stripes
    fine   : fine_grid[0] x fine_grid[1] patches
A pooled sub-region is usable to the degree it stays CLEAN. We score each
sub-region's survival as (1 - occluded_fraction)^2 (convex: a half-occluded
region is badly diluted by the occlusion fill, so it is punished more than
linearly), and average over a branch's sub-regions:

    s_branch = mean_over_subregions (1 - occ_frac_subregion)^2

The convexity is what makes FINER granularity more reliable under a LOCALISED
occlusion: a fully-occluded patch zeroes only 1/8 of `fine` but the entire
single region of `global`. The target is the normalised survival vector:

    target_R = [s_global, s_local, s_fine] / sum(...)

For a CLEAN image every survival is 1 -> target_R = uniform (1/3, 1/3, 1/3),
which tells the gate to fall back to equal fusion when nothing is occluded.
"""

import math
import random

import torch


def _sample_box(H, W, min_area, max_area, aspect_range=(0.5, 2.0), max_attempts=100):
    """Sample a rectangle (top,left,h,w) with area in [min_area,max_area]*H*W.

    Mirrors data.occlusion.RectangleOcclusion's sampling so the train-time
    occlusion distribution matches the one used at eval. Returns None if no
    valid rectangle fit (rare)."""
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
    """Blank out `box` in a normalised CHW tensor (in place)."""
    top, left, h, w = box
    C = img.shape[0]
    if fill == "random":
        img[:, top:top + h, left:left + w] = torch.randn(C, h, w)
    elif fill == "black":
        for c in range(C):
            m = mean[c] if mean is not None else 0.0
            s = std[c] if std is not None else 1.0
            img[c, top:top + h, left:left + w] = (0.0 - m) / s
    else:  # 'mean' -> neutral grey == 0 in normalised space
        img[:, top:top + h, left:left + w] = 0.0
    return img


def _overlap_frac(box, r0, r1, c0, c1):
    """Fraction of sub-region [r0:r1, c0:c1] covered by box (top,left,h,w)."""
    top, left, h, w = box
    b_r0, b_r1, b_c0, b_c1 = top, top + h, left, left + w
    inter_r = max(0, min(r1, b_r1) - max(r0, b_r0))
    inter_c = max(0, min(c1, b_c1) - max(c0, b_c0))
    sub_area = (r1 - r0) * (c1 - c0)
    if sub_area <= 0:
        return 0.0
    return (inter_r * inter_c) / sub_area


def target_reliability(box, H, W, num_stripes=4, fine_grid=(4, 2)):
    """Survival-based target reliability [global, local, fine] summing to 1.

    box=None (clean image) -> uniform. See module docstring for the formula."""
    if box is None:
        return torch.full((3,), 1.0 / 3.0)

    def survival(cells):
        # cells: list of (r0,r1,c0,c1); s = mean (1-occ_frac)^2 over cells.
        vals = [(1.0 - _overlap_frac(box, *cell)) ** 2 for cell in cells]
        return sum(vals) / len(vals)

    # global: whole image (1 cell)
    g_cells = [(0, H, 0, W)]
    # local: num_stripes horizontal bands (full width)
    l_cells = [(int(i * H / num_stripes), int((i + 1) * H / num_stripes), 0, W)
               for i in range(num_stripes)]
    # fine: rows x cols patch grid
    rows, cols = fine_grid
    f_cells = [(int(r * H / rows), int((r + 1) * H / rows),
                int(c * W / cols), int((c + 1) * W / cols))
               for r in range(rows) for c in range(cols)]

    s = torch.tensor([survival(g_cells), survival(l_cells), survival(f_cells)])
    total = s.sum()
    if total <= 0:                       # box covers everything -> fall back uniform
        return torch.full((3,), 1.0 / 3.0)
    return s / total


class OcclusionSupervisor:
    """Applies train-time occlusion to a normalised CHW tensor and returns the
    matching target reliability. Used by ReIDImageDataset for Phase-5 attempt 3.

        occluded_img, target_R = supervisor(img_tensor)   # target_R: [3]
    """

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
        C, H, W = img.shape
        box = None
        if self.max_area > 0.0 and random.random() <= self.p:
            box = _sample_box(H, W, self.min_area, self.max_area, self.aspect_range)
            if box is not None:
                img = _fill_box(img, box, self.fill, self.mean, self.std)
        target = target_reliability(box, H, W, self.num_stripes, self.fine_grid)
        return img, target
