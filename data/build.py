"""
Assemble Datasets and DataLoaders from a config dict.

This is the single entry point the rest of the project uses:

    dm, loaders = build_dataloaders(cfg)
    train_loader   = loaders["train"]
    query_loader   = loaders["query"]
    gallery_loader = loaders["gallery"]

`dm` is the Market1501 object (so callers can read num_train_pids etc.).
"""

from torch.utils.data import DataLoader

from .market1501 import Market1501
from .reid_dataset import ReIDImageDataset
from .transforms import build_transforms
from .sampler import RandomIdentitySampler
from .occlusion_supervision import OcclusionSupervisor


def build_dataloaders(cfg, verbose=True):
    """
    Build train / query / gallery DataLoaders.

    Returns:
        dm      : Market1501 instance (metadata: num_train_pids, ...).
        loaders : dict with keys 'train', 'query', 'gallery'.
    """
    ds_cfg = cfg["dataset"]
    dm = Market1501(
        root=ds_cfg["root"],
        train_dir=ds_cfg["train_dir"],
        query_dir=ds_cfg["query_dir"],
        gallery_dir=ds_cfg["gallery_dir"],
        verbose=verbose,
    )

    train_tfm = build_transforms(cfg, is_train=True)
    test_tfm = build_transforms(cfg, is_train=False)

    # Phase-5 attempt 3: train-time reliability supervision. When enabled, the
    # occlusion is applied by an OcclusionSupervisor (which also returns the
    # target reliability) instead of inside the transform, so the base train
    # transform MUST have occlusion_aug off to avoid double occlusion.
    occ_sup_cfg = cfg.get("occlusion_supervision", {}) or {}
    occ_supervisor = None
    if occ_sup_cfg.get("enabled", False):
        if (cfg.get("occlusion_aug", {}) or {}).get("enabled", False):
            raise ValueError(
                "[build] occlusion_supervision and occlusion_aug are both enabled; "
                "use only one (supervision applies its own occlusion)."
            )
        m = cfg.get("model", {})
        occ_supervisor = OcclusionSupervisor(
            p=occ_sup_cfg.get("p", 0.5),
            min_area=occ_sup_cfg.get("min_area", 0.05),
            max_area=occ_sup_cfg.get("max_area", 0.5),
            fill=occ_sup_cfg.get("fill", "mean"),
            mean=cfg["input"]["pixel_mean"], std=cfg["input"]["pixel_std"],
            num_stripes=m.get("num_stripes", 4),
            fine_grid=tuple(m.get("fine_grid", (4, 2))),
        )
        if verbose:
            print(f"[build] occlusion SUPERVISION on: p={occ_sup_cfg.get('p')} "
                  f"area=[{occ_sup_cfg.get('min_area')},{occ_sup_cfg.get('max_area')}] "
                  f"fill={occ_sup_cfg.get('fill')}")

    train_set = ReIDImageDataset(dm.train, transform=train_tfm,
                                 occ_supervisor=occ_supervisor)
    query_set = ReIDImageDataset(dm.query, transform=test_tfm)
    gallery_set = ReIDImageDataset(dm.gallery, transform=test_tfm)

    dl = cfg["dataloader"]
    common = dict(
        num_workers=dl["num_workers"],
        pin_memory=dl["pin_memory"],
    )

    # Training sampler:
    #   - default: plain random shuffle (Phase 0/1, ID loss only).
    #   - PK sampler: P identities x K instances per batch, required by the
    #     batch-hard triplet loss (Phase 2+). Enabled via cfg['sampler'].
    sampler_cfg = cfg.get("sampler", {}) or {}
    if sampler_cfg.get("type", "random") == "pk":
        train_sampler = RandomIdentitySampler(
            dm.train,
            batch_size=dl["batch_size"],
            num_instances=sampler_cfg.get("num_instances", 4),
        )
        train_loader = DataLoader(
            train_set,
            batch_size=dl["batch_size"],
            sampler=train_sampler,   # sampler and shuffle are mutually exclusive
            drop_last=True,
            **common,
        )
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=dl["batch_size"],
            shuffle=True,          # plain random shuffle.
            drop_last=True,        # keep batch size constant for BN stability.
            **common,
        )
    # Evaluation loaders: no shuffle, keep every sample (drop_last=False).
    query_loader = DataLoader(
        query_set, batch_size=dl["batch_size"], shuffle=False,
        drop_last=False, **common,
    )
    gallery_loader = DataLoader(
        gallery_set, batch_size=dl["batch_size"], shuffle=False,
        drop_last=False, **common,
    )

    loaders = {
        "train": train_loader,
        "query": query_loader,
        "gallery": gallery_loader,
    }
    return dm, loaders
