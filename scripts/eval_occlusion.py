"""
Phase 3 experiment: evaluate a trained model under increasing synthetic
occlusion of the QUERY images (the gallery is kept clean).

Design of the controlled experiment:
  * The gallery is extracted ONCE (clean) and reused for every severity.
  * For each severity bucket the SAME query images are occluded with a random
    rectangle whose area falls in that bucket's range, then re-evaluated.
  * Occlusion is deterministic (seeded, num_workers=0) so the run is reproducible.

Question being answered: does increasing occlusion reduce Rank-1 / mAP, and by
how much? This is the baseline degradation curve that later phases must improve.

Usage:
    python scripts/eval_occlusion.py --config configs/phase2_triplet.yaml \
        --checkpoint checkpoints/phase2_triplet.pth --fill mean
"""

import argparse
import json
import os
import sys
from datetime import datetime

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (set_seed, load_config, PROJECT_ROOT,
                   save_occlusion_examples_grid, save_occlusion_curve)
from data import Market1501, ReIDImageDataset, build_transforms
from data.occlusion import RectangleOcclusion, SEVERITY_BUCKETS
from models import build_model
from evaluation import extract_features, distmat_from_features, eval_market1501


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase2_triplet.yaml")
    p.add_argument("--checkpoint", default="checkpoints/phase2_triplet.pth")
    p.add_argument("--fill", default="mean", choices=["mean", "black", "random"])
    args = p.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["train"]["use_amp"]

    print("=" * 64)
    print("PHASE 3 — OCCLUSION ROBUSTNESS SWEEP")
    print(f"  model checkpoint : {args.checkpoint}")
    print(f"  occlusion fill   : {args.fill}")
    print("=" * 64)

    dm = Market1501(root=cfg["dataset"]["root"], verbose=True)
    model = build_model(cfg, dm.num_train_pids).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"loaded checkpoint (epoch {ckpt.get('epoch')})")

    dl = cfg["dataloader"]
    mean, std = cfg["input"]["pixel_mean"], cfg["input"]["pixel_std"]
    test_tfm = build_transforms(cfg, is_train=False)

    # ---- gallery features once (clean) ----
    gallery_loader = DataLoader(
        ReIDImageDataset(dm.gallery, test_tfm),
        batch_size=dl["batch_size"], shuffle=False,
        num_workers=dl["num_workers"], pin_memory=dl["pin_memory"])
    gf, g_pids, g_camids, _ = extract_features(model, gallery_loader, device,
                                               use_amp, desc="gallery (clean)")

    # ---- sweep over severities ----
    results = []
    print("\n severity | Rank-1  Rank-5  Rank-10   mAP")
    print(" ---------|-------------------------------")
    for label, lo, hi in SEVERITY_BUCKETS:
        if hi <= 0.0:
            q_tfm = test_tfm                      # clean reference
        else:
            occ = RectangleOcclusion(lo, hi, fill=args.fill, mean=mean, std=std)
            q_tfm = T.Compose(list(test_tfm.transforms) + [occ])

        query_set = ReIDImageDataset(dm.query, q_tfm)
        # num_workers=0 + reseed => identical occlusion every run (reproducible).
        set_seed(seed)
        query_loader = DataLoader(query_set, batch_size=dl["batch_size"],
                                  shuffle=False, num_workers=0)
        qf, q_pids, q_camids, _ = extract_features(model, query_loader, device,
                                                   use_amp, desc=f"query {label}")

        distmat = distmat_from_features(qf, gf)
        cmc, mAP = eval_market1501(distmat, q_pids, g_pids, q_camids, g_camids)
        row = {"label": label, "min_frac": lo, "max_frac": hi,
               "rank1": float(cmc[0]), "rank5": float(cmc[4]),
               "rank10": float(cmc[9]), "mAP": float(mAP)}
        results.append(row)
        print(f" {label:8s} | {cmc[0]*100:5.2f}   {cmc[4]*100:5.2f}   "
              f"{cmc[9]*100:5.2f}   {mAP*100:5.2f}")

    # ---- save record + plots + example grid ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", f"phase3_occlusion_{ts}")
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "fill": args.fill,
                   "seed": seed, "results": results}, f, indent=2)

    vis = os.path.join(PROJECT_ROOT, "visualizations")
    curve_path = save_occlusion_curve(results, os.path.join(vis, "phase3_occlusion_curve.png"))
    grid_path = save_occlusion_examples_grid(
        dm.query, cfg, SEVERITY_BUCKETS,
        os.path.join(vis, "phase3_occlusion_examples.png"),
        num_examples=6, seed=seed, fill=args.fill)

    # degradation summary
    clean_r1 = results[0]["rank1"] * 100
    worst_r1 = results[-1]["rank1"] * 100
    clean_map = results[0]["mAP"] * 100
    worst_map = results[-1]["mAP"] * 100
    print("\n" + "=" * 64)
    print(f"Degradation clean -> {results[-1]['label']}: "
          f"Rank-1 {clean_r1:.2f} -> {worst_r1:.2f}  ({worst_r1-clean_r1:+.2f}) | "
          f"mAP {clean_map:.2f} -> {worst_map:.2f}  ({worst_map-clean_map:+.2f})")
    print(f"results  -> {os.path.join(exp_dir, 'results.json')}")
    print(f"curve    -> {curve_path}")
    print(f"examples -> {grid_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
