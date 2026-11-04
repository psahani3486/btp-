"""
Phase 6 Domain Generalization Evaluation (Market-1501 -> DukeMTMC-reID).

Evaluates the domain generalizability of models trained on Market-1501 when
deployed on an unseen target domain (DukeMTMC-reID).

Compares:
  - Phase 1 Baseline (ResNet50)
  - Phase 5 Adaptive Reliability (MGN + Adaptive Reliability)
  - Phase 6 Domain Generalizable Model (MGN + Adaptive Reliability + GRL Domain Discriminator)
"""

import argparse
import os
import sys
import json
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import set_seed, load_config, PROJECT_ROOT
from data.dukemtmc import DukeMTMC
from data.reid_dataset import ReIDImageDataset
from data.transforms import build_transforms
from models import build_model
from evaluation.metrics import eval_market1501
from evaluation.evaluator import distmat_from_features


@torch.no_grad()
def extract_features(model, loader, device, use_amp=False, desc="extract"):
    model.eval()
    features, pids, camids = [], [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            out = model(imgs)

        # Handle different model output formats
        if isinstance(out, dict):
            feat = out.get("fused", out.get("feat", None))
            if feat is None and "embs" in out:
                # Average pooling if no fused
                feat = torch.stack(list(out["embs"].values()), dim=0).mean(dim=0)
        elif isinstance(out, tuple):
            feat = out[0]
        else:
            feat = out

        # L2 normalize for retrieval
        feat = torch.nn.functional.normalize(feat.float(), p=2, dim=1)
        features.append(feat.cpu())
        pids.append(batch["person_id"].numpy())
        camids.append(batch["camera_id"].numpy())

    return torch.cat(features, dim=0).numpy(), np.concatenate(pids), np.concatenate(camids)


def evaluate_model_on_dukemtmc(checkpoint_path, model_type, config_path, duke_root="DukeMTMC-reID", device="cuda"):
    cfg = load_config(config_path)
    cfg["model"]["name"] = model_type
    
    dm = DukeMTMC(root=duke_root, verbose=False)
    test_tfm = build_transforms(cfg, is_train=False)

    q_loader = DataLoader(
        ReIDImageDataset(dm.query, test_tfm),
        batch_size=cfg["dataloader"]["batch_size"],
        shuffle=False,
        num_workers=cfg["dataloader"]["num_workers"],
    )
    g_loader = DataLoader(
        ReIDImageDataset(dm.gallery, test_tfm),
        batch_size=cfg["dataloader"]["batch_size"],
        shuffle=False,
        num_workers=cfg["dataloader"]["num_workers"],
    )

    model = build_model(cfg, num_classes=751).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    
    # Strip any potential prefix if needed
    model.load_state_dict(sd, strict=False)
    model.eval()

    print(f"Extracting query features for {os.path.basename(checkpoint_path)}...")
    q_feats, q_pids, q_camids = extract_features(model, q_loader, device, desc="query")
    print(f"Extracting gallery features for {os.path.basename(checkpoint_path)}...")
    g_feats, g_pids, g_camids = extract_features(model, g_loader, device, desc="gallery")

    print("Computing distance matrix...")
    distmat = distmat_from_features(q_feats, g_feats)

    print("Computing metrics...")
    cmc, m_ap = eval_market1501(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=10)
    
    return {
        "checkpoint": os.path.basename(checkpoint_path),
        "rank1": float(cmc[0]),
        "rank5": float(cmc[4]),
        "rank10": float(cmc[9]),
        "mAP": float(m_ap),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6_domain.yaml")
    parser.add_argument("--duke_root", default="DukeMTMC-reID")
    parser.add_argument("--compare_all", action="store_true", default=True,
                        help="Compare Baseline vs Adaptive vs Domain Generalizable")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("PHASE 6: CROSS-DOMAIN GENERALIZATION EVALUATION (Market-1501 -> DukeMTMC-reID)")
    print(f"Device: {device}")
    print("=" * 70)

    checkpoints_to_eval = []
    if args.compare_all:
        if os.path.exists("checkpoints/phase1_baseline.pth"):
            checkpoints_to_eval.append(("checkpoints/phase1_baseline.pth", "resnet50_baseline", "configs/phase1_baseline.yaml", "Phase 1: ResNet50 Baseline"))
        if os.path.exists("checkpoints/phase5_reliability_sup.pth"):
            checkpoints_to_eval.append(("checkpoints/phase5_reliability_sup.pth", "reliability", "configs/phase5_reliability.yaml", "Phase 5: Adaptive Reliability"))
        if os.path.exists("checkpoints/phase6_domain_generalizable.pth"):
            checkpoints_to_eval.append(("checkpoints/phase6_domain_generalizable.pth", "domain", "configs/phase6_domain.yaml", "Phase 6: Domain Generalizable (Ours)"))
    else:
        checkpoints_to_eval.append(("checkpoints/phase6_domain_generalizable.pth", "domain", args.config, "Phase 6: Domain Generalizable"))

    results = []
    for ckpt_path, m_type, cfg_path, desc in checkpoints_to_eval:
        print(f"\n---> Evaluating {desc} on unseen DukeMTMC-reID target domain:")
        res = evaluate_model_on_dukemtmc(ckpt_path, m_type, cfg_path, duke_root=args.duke_root, device=device)
        res["model_name"] = desc
        results.append(res)
        print(f"Result: Rank-1 = {res['rank1']*100:.2f}% | Rank-5 = {res['rank5']*100:.2f}% | mAP = {res['mAP']*100:.2f}%")

    print("\n" + "=" * 70)
    print(f"{'Model':<40} | {'Rank-1':<8} | {'Rank-5':<8} | {'mAP':<8}")
    print("-" * 70)
    for r in results:
        print(f"{r['model_name']:<40} | {r['rank1']*100:6.2f}% | {r['rank5']*100:6.2f}% | {r['mAP']*100:6.2f}%")
    print("=" * 70)

    # Save to experiments
    os.makedirs("experiments/domain_generalization", exist_ok=True)
    out_path = "experiments/domain_generalization/cross_domain_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved cross-domain results to {out_path}")


if __name__ == "__main__":
    main()

