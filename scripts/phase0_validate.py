"""
Phase 0 validation / smoke test.

Runs every Phase-0 checkpoint from the project plan:
  - parse the dataset into train/query/gallery
  - print id / image / camera statistics
  - build DataLoaders
  - pull one batch and assert tensor shapes, dtypes, and value ranges
  - report parsed person-id and camera-id ranges
  - save a sample-image grid and dataset-statistics plots

Usage:
    # against the real dataset (path comes from the config):
    python scripts/phase0_validate.py --config configs/market1501.yaml

    # against a config that points at the dummy dataset:
    python scripts/phase0_validate.py --config configs/_dummy.yaml
"""

import argparse
import os
import sys

import torch

# Make the project root importable when running this file directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import set_seed, load_config, PROJECT_ROOT
from utils.visualize import save_sample_grid, save_split_statistics_plot
from data import build_dataloaders


def _check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
    return condition


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/market1501.yaml")
    parser.add_argument("--n-samples", type=int, default=8,
                        help="how many images to show in the sample grid.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    print("=" * 60)
    print("PHASE 0 VALIDATION")
    print("=" * 60)
    print(f"config          : {args.config}")
    print(f"dataset.root    : {cfg['dataset']['root']}")
    print(f"input size      : {cfg['input']['height']} x {cfg['input']['width']}")
    print(f"batch size      : {cfg['dataloader']['batch_size']}")
    print(f"device available: cuda={torch.cuda.is_available()}")
    print("-" * 60)

    # ---- build data ------------------------------------------------------
    dm, loaders = build_dataloaders(cfg, verbose=True)

    all_ok = True

    # ---- statistics sanity ----------------------------------------------
    print("\n[1] Split statistics")
    all_ok &= _check("train has images", dm.num_train_imgs > 0, f"{dm.num_train_imgs} imgs")
    all_ok &= _check("query has images", dm.num_query_imgs > 0, f"{dm.num_query_imgs} imgs")
    all_ok &= _check("gallery has images", dm.num_gallery_imgs > 0, f"{dm.num_gallery_imgs} imgs")
    all_ok &= _check("train ids relabeled to 0..N-1",
                     min(p for _, p, _ in dm.train) == 0
                     and max(p for _, p, _ in dm.train) == dm.num_train_pids - 1,
                     f"pid range [0, {dm.num_train_pids - 1}]")

    # ---- id / camera ranges ---------------------------------------------
    print("\n[2] Parsed id / camera ranges")
    train_cams = sorted({c for _, _, c in dm.train})
    q_pids = sorted({p for _, p, _ in dm.query})
    print(f"  train camera ids : {train_cams}")
    print(f"  query pid count  : {len(q_pids)} (min={min(q_pids)}, max={max(q_pids)})")
    all_ok &= _check("camera ids are 0-indexed & non-negative",
                     min(train_cams) >= 0, f"min cam = {min(train_cams)}")

    # ---- one batch from the train loader --------------------------------
    print("\n[3] One train batch")
    batch = next(iter(loaders["train"]))
    imgs = batch["image"]
    pids = batch["person_id"]
    camids = batch["camera_id"]
    paths = batch["path"]

    bs = cfg["dataloader"]["batch_size"]
    exp_shape = (bs, 3, cfg["input"]["height"], cfg["input"]["width"])
    print(f"  image tensor    : shape={tuple(imgs.shape)} dtype={imgs.dtype}")
    print(f"  person_id       : shape={tuple(pids.shape)} dtype={pids.dtype}")
    print(f"  camera_id       : shape={tuple(camids.shape)} dtype={camids.dtype}")
    print(f"  path[0]         : {os.path.basename(paths[0])}")
    print(f"  pixel range     : min={imgs.min():.3f}  max={imgs.max():.3f}  mean={imgs.mean():.3f}")

    all_ok &= _check("image batch shape", tuple(imgs.shape) == exp_shape, str(exp_shape))
    all_ok &= _check("image dtype float32", imgs.dtype == torch.float32)
    all_ok &= _check("pids are integer tensor", pids.dtype in (torch.int64, torch.int32))
    all_ok &= _check("labels within [0, num_train_pids)",
                     int(pids.min()) >= 0 and int(pids.max()) < dm.num_train_pids)
    # After ImageNet normalisation, values are roughly in [-2.7, 2.7], not [0,1].
    all_ok &= _check("normalised (not raw [0,1]) pixels",
                     float(imgs.min()) < -0.5 and float(imgs.max()) > 0.5,
                     f"[{imgs.min():.2f}, {imgs.max():.2f}]")

    # ---- move a batch to GPU (if available) -----------------------------
    if torch.cuda.is_available():
        imgs_gpu = imgs.to("cuda", non_blocking=True)
        all_ok &= _check("batch moves to CUDA", imgs_gpu.is_cuda)
        del imgs_gpu
        torch.cuda.empty_cache()

    # ---- visual outputs --------------------------------------------------
    print("\n[4] Saving visual outputs")
    vis_dir = os.path.join(PROJECT_ROOT, "visualizations")
    grid_path = os.path.join(vis_dir, "phase0_sample_batch.png")
    stats_path = os.path.join(vis_dir, "phase0_dataset_stats.png")
    # Use the deterministic test transform for a cleaner grid (no random crop).
    save_sample_grid(loaders["query"], cfg, grid_path, n=args.n_samples)
    save_split_statistics_plot(dm, stats_path)
    print(f"  sample grid  -> {grid_path}")
    print(f"  stats plot   -> {stats_path}")

    print("\n" + "=" * 60)
    print("RESULT:", "ALL CHECKS PASSED [OK]" if all_ok else "SOME CHECKS FAILED [FAIL]")
    print("=" * 60)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
