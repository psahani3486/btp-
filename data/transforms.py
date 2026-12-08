"""
Image preprocessing / augmentation.

Two pipelines:
  - train : resize -> pad+random-crop -> random horizontal flip -> to-tensor
            -> normalise. The small random shifts/flips make the model more
            robust and reduce overfitting.
  - test  : resize -> to-tensor -> normalise. NO randomness, so that query and
            gallery features are deterministic and evaluation is reproducible.

Normalisation uses ImageNet mean/std because the backbone (ResNet50, added in
Phase 1) is ImageNet-pretrained and expects inputs in that distribution.

Optional TRAIN-time occlusion augmentation (Phase 5): when cfg['occlusion_aug']
is enabled, a RectangleOcclusion is appended to the *train* pipeline (after
Normalize, since it operates on normalised CHW tensors). This is what gives the
reliability estimator a signal to learn from -- it sees a mix of clean and
occluded images so it can learn to down-weight a corrupted granularity. The test
pipeline is never touched, so evaluation stays deterministic.
"""

import torchvision.transforms as T

from .occlusion import RectangleOcclusion


def build_transforms(cfg, is_train):
    """
    Build a torchvision transform from the config dict.

    Args:
        cfg      : full config dict (needs cfg['input'] and cfg['augmentation']).
        is_train : True -> augmented train pipeline; False -> deterministic test.
    """
    h = cfg["input"]["height"]
    w = cfg["input"]["width"]
    mean = cfg["input"]["pixel_mean"]
    std = cfg["input"]["pixel_std"]

    if is_train:
        aug = cfg.get("augmentation", {})
        pad = aug.get("pad", 10)
        flip_p = aug.get("random_horizontal_flip", 0.5)
        pipeline = [
            T.Resize((h, w)),
            T.Pad(pad),                       # add a border of `pad` pixels
            T.RandomCrop((h, w)),             # crop back -> small random shift
            T.RandomHorizontalFlip(p=flip_p),
        ]
        cj = aug.get("color_jitter", 0.0)
        if cj and float(cj) > 0:
            cj_val = float(cj)
            pipeline.append(T.ColorJitter(
                brightness=cj_val, contrast=cj_val,
                saturation=cj_val, hue=min(0.1, cj_val * 0.5),
            ))
        gray_p = aug.get("random_grayscale", 0.0)
        if gray_p and float(gray_p) > 0:
            pipeline.append(T.RandomGrayscale(p=float(gray_p)))
        pipeline.extend([
            T.ToTensor(),                     # [0,255] PIL -> [0,1] tensor, CHW
            T.Normalize(mean=mean, std=std),  # -> roughly zero-mean/unit-std
        ])
        occ = cfg.get("occlusion_aug", {}) or {}
        if occ.get("enabled", False):
            # Applied to a fraction `p` of images, spanning a mix of severities
            # so the reliability MLP sees both clean and occluded examples.
            pipeline.append(RectangleOcclusion(
                min_area=occ.get("min_area", 0.05),
                max_area=occ.get("max_area", 0.5),
                fill=occ.get("fill", "mean"),
                mean=mean, std=std,
                p=occ.get("p", 0.5),
            ))
        return T.Compose(pipeline)

    return T.Compose([
        T.Resize((h, w)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
