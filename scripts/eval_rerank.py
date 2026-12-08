"""
Evaluate existing Phase 6 checkpoint on DukeMTMC-reID with:
  1. Standard single-view cosine/Euclidean retrieval
  2. + Horizontal Flip Test-Time Augmentation (Flip-TTA)
  3. + k-Reciprocal Re-Ranking (Zhong et al., CVPR 2017)

Measures the exact zero-retraining improvement on full DukeMTMC-reID (2,228 x 17,661).
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.seed import set_seed
from utils.config import load_config
from data.dukemtmc import DukeMTMC
from data.reid_dataset import ReIDImageDataset
from data.transforms import build_transforms
from models import build_model
from evaluation.rerank import extract_features_tta, k_reciprocal_rerank


def eval_fast_distmat(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=10):
    indices = np.argsort(distmat, axis=1)
    q_pids = np.asarray(q_pids)
    g_pids = np.asarray(g_pids)
    q_camids = np.asarray(q_camids)
    g_camids = np.asarray(g_camids)

    num_q, num_g = indices.shape
    max_rank = min(max_rank, num_g)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc, all_ap = [], []
    for q_idx in range(num_q):
        order = indices[q_idx]
        remove = (g_pids[order] == q_pids[q_idx]) & (g_camids[order] == q_camids[q_idx])
        raw_cmc = matches[q_idx][~remove]
        if not np.any(raw_cmc):
            continue
        cmc = raw_cmc[:max_rank].cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc)
        pos = np.flatnonzero(raw_cmc)
        ap = ((np.arange(1, len(pos) + 1, dtype=np.float64)) / (pos + 1.0)).mean()
        all_ap.append(ap)

    cmc_avg = np.asarray(all_cmc, dtype=np.float32).mean(axis=0)
    return {
        "rank1": round(float(cmc_avg[0]) * 100, 2),
        "rank5": round(float(cmc_avg[4]) * 100, 2),
        "rank10": round(float(cmc_avg[9]) * 100, 2),
        "mAP": round(float(np.mean(all_ap)) * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6_domain.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/phase6_domain_generalizable.pth")
    parser.add_argument("--out", default="experiments/rerank_verification.json")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"EVALUATION: Flip-TTA + k-Reciprocal Re-Ranking ({device})")
    print(f"Checkpoint: {args.checkpoint}")
    print("=" * 72)

    dm = DukeMTMC("DukeMTMC-reID", verbose=False)
    cfg = load_config(args.config)
    test_tfm = build_transforms(cfg, is_train=False)

    bs = 128 if device.type == "cuda" else 32
    q_loader = DataLoader(ReIDImageDataset(dm.query, test_tfm), batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
    g_loader = DataLoader(ReIDImageDataset(dm.gallery, test_tfm), batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(cfg, num_classes=751).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)

    # 1. Standard extraction (no flip)
    t0 = time.time()
    qf_std, qp, qc = extract_features_tta(model, q_loader, device, kind="domain", flip_tta=False)
    gf_std, gp, gc = extract_features_tta(model, g_loader, device, kind="domain", flip_tta=False)
    dist_std = (2.0 - 2.0 * (qf_std.to(device) @ gf_std.to(device).t())).clamp(min=0.0).cpu().numpy()
    res_std = eval_fast_distmat(dist_std, qp, gp, qc, gc)
    print(f"[1] Standard (No TTA / No Rerank):         {res_std} ({time.time()-t0:.1f}s)")

    # 2. + Flip-TTA
    t0 = time.time()
    qf_tta, _, _ = extract_features_tta(model, q_loader, device, kind="domain", flip_tta=True)
    gf_tta, _, _ = extract_features_tta(model, g_loader, device, kind="domain", flip_tta=True)
    dist_tta = (2.0 - 2.0 * (qf_tta.to(device) @ gf_tta.to(device).t())).clamp(min=0.0).cpu().numpy()
    res_tta = eval_fast_distmat(dist_tta, qp, gp, qc, gc)
    print(f"[2] + Horizontal Flip-TTA:               {res_tta} ({time.time()-t0:.1f}s)")

    # 3. + k-Reciprocal Re-Ranking (on Flip-TTA features)
    t0 = time.time()
    dist_rr = k_reciprocal_rerank(qf_tta, gf_tta, k1=20, k2=6, lambda_value=0.3, device=device)
    res_rr = eval_fast_distmat(dist_rr, qp, gp, qc, gc)
    print(f"[3] + Flip-TTA + k-Reciprocal Re-Rank:   {res_rr} ({time.time()-t0:.1f}s)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "dataset": "DukeMTMC-reID (2,228 query / 17,661 gallery)",
        "standard": res_std,
        "flip_tta": res_tta,
        "flip_tta_plus_rerank": res_rr,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
