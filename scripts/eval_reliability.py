"""
Phase 5 evaluation: adaptive vs fixed fusion under clean + increasing occlusion.

This is the headline experiment for the main contribution. Using the trained
reliability estimator we extract, per image, the three branch embeddings AND the
learned reliability weights R=[Rg,Rl,Rf]. On IDENTICAL features we then compare
two fusion rules at every occlusion severity:

    FIXED    : equal weights 1/1/1  (== Phase-4 config C, the baseline).
    ADAPTIVE : the model's per-image learned weights R  (Phase 5).

The gallery is kept clean and extracted once; the query is occluded per severity
bucket (deterministic). We report Rank-1/mAP for both rules, and the MEAN learned
query weights per severity -- the direct test of the thesis claim that weight
shifts away from global toward local/fine as occlusion grows.

Usage:
    python scripts/eval_reliability.py --config configs/phase5_reliability.yaml \
        --checkpoint checkpoints/phase5_reliability.pth --fill mean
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
                   save_fixed_vs_adaptive_curves, save_reliability_weights_curve)
from data import Market1501, ReIDImageDataset, build_transforms
from data.occlusion import RectangleOcclusion, SEVERITY_BUCKETS
from models import build_model
from evaluation import extract_reliability_features, score_fixed_vs_adaptive


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase5_reliability.yaml")
    p.add_argument("--checkpoint", default="checkpoints/phase5_reliability.pth")
    p.add_argument("--fill", default="mean", choices=["mean", "black", "random"])
    args = p.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["train"]["use_amp"]

    print("=" * 74)
    print("PHASE 5 - ADAPTIVE vs FIXED FUSION UNDER CLEAN + OCCLUSION")
    print(f"  checkpoint: {args.checkpoint}   fill: {args.fill}")
    print("=" * 74)

    dm = Market1501(root=cfg["dataset"]["root"], verbose=True)
    model = build_model(cfg, dm.num_train_pids).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])   # full model (frozen MGN + MLP + fused cls)
    branch_names = model.branch_names
    print(f"loaded checkpoint (epoch {ckpt.get('epoch')}, "
          f"best adaptive clean Rank-1 {ckpt.get('best_rank1', float('nan'))*100:.2f})")

    dl = cfg["dataloader"]
    mean, std = cfg["input"]["pixel_mean"], cfg["input"]["pixel_std"]
    test_tfm = build_transforms(cfg, is_train=False)

    # Gallery: clean, extracted once (features + its own learned weights).
    gallery_loader = DataLoader(
        ReIDImageDataset(dm.gallery, test_tfm), batch_size=dl["batch_size"],
        shuffle=False, num_workers=dl["num_workers"], pin_memory=dl["pin_memory"])
    g_feats, g_weights, g_pids, g_camids = extract_reliability_features(
        model, gallery_loader, device, use_amp, desc="gallery (clean)")

    results = []             # per-severity {label, fixed:{...}, adaptive:{...}}
    weights_by_severity = [] # per-severity {label, weights:[wg,wl,wf]}
    table = []               # flat rows for JSON

    hdr = f"{'severity':9s} | {'rule':8s} | Rank-1  Rank-5  Rank-10   mAP  | mean R (g/l/f)"
    print("\n" + hdr)
    print("-" * 74)
    for label, lo, hi in SEVERITY_BUCKETS:
        if hi <= 0.0:
            q_tfm = test_tfm
        else:
            occ = RectangleOcclusion(lo, hi, fill=args.fill, mean=mean, std=std)
            q_tfm = T.Compose(list(test_tfm.transforms) + [occ])

        set_seed(seed)  # deterministic occlusion placement
        query_loader = DataLoader(ReIDImageDataset(dm.query, q_tfm),
                                  batch_size=dl["batch_size"], shuffle=False,
                                  num_workers=0)
        q_feats, q_weights, q_pids, q_camids = extract_reliability_features(
            model, query_loader, device, use_amp, desc=f"query {label}")

        res = score_fixed_vs_adaptive(branch_names,
                                      q_feats, q_weights, q_pids, q_camids,
                                      g_feats, g_weights, g_pids, g_camids)
        wmean = q_weights.mean(dim=0).tolist()   # [wg, wl, wf] on the query set
        results.append({"label": label, **res})
        weights_by_severity.append({"label": label, "weights": wmean})

        wstr = "/".join(f"{w:.3f}" for w in wmean)
        for rule in ("fixed", "adaptive"):
            r = res[rule]
            table.append({"severity": label, "rule": rule, **r,
                          "mean_weights": wmean})
            print(f"{label:9s} | {rule:8s} | {r['rank1']*100:5.2f}   "
                  f"{r['rank5']*100:5.2f}   {r['rank10']*100:5.2f}   {r['mAP']*100:5.2f}  | {wstr}")
        print("-" * 74)

    # ---- save record + plots ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", f"phase5_eval_{ts}")
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "fill": args.fill,
                   "branch_names": branch_names, "table": table}, f, indent=2)

    vis = os.path.join(PROJECT_ROOT, "visualizations")
    r1_path = save_fixed_vs_adaptive_curves(
        results, os.path.join(vis, "phase5_fixed_vs_adaptive_rank1.png"), metric="rank1")
    map_path = save_fixed_vs_adaptive_curves(
        results, os.path.join(vis, "phase5_fixed_vs_adaptive_map.png"), metric="mAP")
    w_path = save_reliability_weights_curve(
        weights_by_severity, branch_names,
        os.path.join(vis, "phase5_weights_vs_occlusion.png"))

    print(f"\nresults -> {os.path.join(exp_dir, 'results.json')}")
    print(f"plots   -> {r1_path}\n           {map_path}\n           {w_path}")
    print("=" * 74)


if __name__ == "__main__":
    main()
