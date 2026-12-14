"""Training and evaluation image preprocessing pipelines."""

import torchvision.transforms as T

from .occlusion import RectangleOcclusion

def build_transforms(cfg, is_train):
    """Construct train (augmented) or test (deterministic) torchvision transform pipeline."""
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
            T.Pad(pad),
            T.RandomCrop((h, w)),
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
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        occ = cfg.get("occlusion_aug", {}) or {}
        if occ.get("enabled", False):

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
