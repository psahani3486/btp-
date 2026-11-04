"""
Phase 4 evaluation: A/B/C fusion configs under clean + increasing occlusion.

For the multi-granular model, evaluate three fixed-fusion configs
    A = global,  B = global+local,  C = global+local+fine
at each occlusion severity (query occluded, gallery clean, gallery extracted
once). Produces the config x severity table and per-config degradation curves.

Question: does adding local/fine features help, and does it help MORE as
occlusion increases (where global should become unreliable)?

Usage:
    python scripts/eval_mgn.py --config configs/phase4_mgn.yaml \
        --checkpoint checkpoints/phase4_mgn.pth --fill mean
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

from utils import (set_seed, load_config, PROJECT_ROOT, save_mgn_occlusion_curves)
from data import Market1501, ReIDImageDataset, build_transforms
from data.occlusion import RectangleOcclusion, SEVERITY_BUCKETS
from models import build_model
from evaluation import extract_mgn_features, evaluate_configs, FUSION_CONFIGS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase4_mgn.yaml")
    p.add_argument("--checkpoint", default="checkpoints/phase4_mgn.pth")
    p.add_argument("--fill", default="mean", choices=["mean", "black", "random"])
    args = p.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["train"]["use_amp"]

    print("=" * 68)
    print("PHASE 4 — MULTI-GRANULAR A/B/C UNDER CLEAN + OCCLUSION")
    print(f"  checkpoint: {args.checkpoint}   fill: {args.fill}")
    print("=" * 68)

    dm = Market1501(root=cfg["dataset"]["root"], verbose=True)
    model = build_model(cfg, dm.num_train_pids).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"loaded checkpoint (epoch {ckpt.get('epoch')})")

    dl = cfg["dataloader"]
    mean, std = cfg["input"]["pixel_mean"], cfg["input"]["pixel_std"]
    test_tfm = build_transforms(cfg, is_train=False)

    # gallery per-branch features (clean), extracted once.
    gallery_loader = DataLoader(
        ReIDImageDataset(dm.gallery, test_tfm), batch_size=dl["batch_size"],
        shuffle=False, num_workers=dl["num_workers"], pin_memory=dl["pin_memory"])
    g_feats, g_pids, g_camids = extract_mgn_features(
        model, gallery_loader, device, use_amp, desc="gallery (clean)")

    # results_by_config[config_name] = list of {label, rank1, rank5, rank10, mAP}
    results_by_config = {name: [] for name in FUSION_CONFIGS}
    table = []   # rows for JSON

    print(f"\n{'severity':9s} | {'config':22s} | Rank-1  Rank-5  Rank-10   mAP")
    print("-" * 68)
    for label, lo, hi in SEVERITY_BUCKETS:
        if hi <= 0.0:
            q_tfm = test_tfm
        else:
            occ = RectangleOcclusion(lo, hi, fill=args.fill, mean=mean, std=std)
            q_tfm = T.Compose(list(test_tfm.transforms) + [occ])

        set_seed(seed)  # deterministic occlusion
        query_loader = DataLoader(ReIDImageDataset(dm.query, q_tfm),
                                  batch_size=dl["batch_size"], shuffle=False,
                                  num_workers=0)
        q_feats, q_pids, q_camids = extract_mgn_features(
            model, query_loader, device, use_amp, desc=f"query {label}")

        res = evaluate_configs(q_feats, q_pids, q_camids,
                               g_feats, g_pids, g_camids, FUSION_CONFIGS)
        for name in FUSION_CONFIGS:
            r = res[name]
            results_by_config[name].append({"label": label, **r})
            table.append({"severity": label, "config": name, **r})
            print(f"{label:9s} | {name:22s} | {r['rank1']*100:5.2f}   "
                  f"{r['rank5']*100:5.2f}   {r['rank10']*100:5.2f}   {r['mAP']*100:5.2f}")
        print("-" * 68)

    # ---- save record + plots ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", f"phase4_eval_{ts}")
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "fill": args.fill,
                   "table": table}, f, indent=2)

    vis = os.path.join(PROJECT_ROOT, "visualizations")
    r1_path = save_mgn_occlusion_curves(results_by_config,
                                        os.path.join(vis, "phase4_abc_rank1_vs_occlusion.png"),
                                        metric="rank1")
    map_path = save_mgn_occlusion_curves(results_by_config,
                                         os.path.join(vis, "phase4_abc_map_vs_occlusion.png"),
                                         metric="mAP")
    print(f"\nresults -> {os.path.join(exp_dir, 'results.json')}")
    print(f"plots   -> {r1_path}\n           {map_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
