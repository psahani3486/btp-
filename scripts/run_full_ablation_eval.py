"""
Run complete, genuine ablation and cross-domain evaluation across all trained
phases (Phase 1, Phase 2, Phase 4 MGN A/B/C, Phase 5 Adaptive, Phase 6 DG)
on the full DukeMTMC-reID benchmark (2,228 queries vs 17,661 gallery images).
Also measures occlusion robustness (clean vs 30-50% vs 50-70%) comparing
Fixed MGN fusion vs Adaptive Reliability + DG.
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.seed import set_seed
from utils.config import load_config
from data.dukemtmc import DukeMTMC
from data.reid_dataset import ReIDImageDataset
from data.transforms import build_transforms
from data.occlusion import RectangleOcclusion
from models import build_model
from evaluation.metrics import eval_market1501
from evaluation.evaluator import distmat_from_features
from evaluation.mgn_eval import fuse


@torch.no_grad()
def extract_single_vec(model, loader, device, kind="baseline"):
    model.eval()
    feats, pids, camids = [], [], []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            out = model(imgs)
        if kind in ("baseline", "triplet"):
            vec = out
        elif kind in ("reliability", "domain"):
            vec = out["fused"]
        else:
            raise ValueError(kind)
        feats.append(F.normalize(vec.float(), p=2, dim=1).cpu())
        pids.append(batch["person_id"].numpy())
        camids.append(batch["camera_id"].numpy())
    return torch.cat(feats, dim=0), np.concatenate(pids), np.concatenate(camids)


@torch.no_grad()
def extract_mgn_branches(model, loader, device):
    model.eval()
    b_feats = {b: [] for b in model.branch_names}
    pids, camids = [], []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            embs = model(imgs)
        for b in b_feats:
            b_feats[b].append(embs[b].float().cpu())
        pids.append(batch["person_id"].numpy())
        camids.append(batch["camera_id"].numpy())
    return {b: torch.cat(v, dim=0) for b, v in b_feats.items()}, np.concatenate(pids), np.concatenate(camids)


def eval_reid_fast(qf, q_pids, q_camids, gf, g_pids, g_camids, device, max_rank=10):
    """Exact GPU-accelerated equivalent of evaluation.metrics.eval_market1501."""
    qf_d = F.normalize(qf.to(device), p=2, dim=1)
    gf_d = F.normalize(gf.to(device), p=2, dim=1)
    # Cosine similarity descending == Euclidean distance ascending on unit-norm vectors
    sims = qf_d @ gf_d.T
    indices = torch.argsort(sims, dim=1, descending=True).cpu().numpy()

    q_pids = np.asarray(q_pids)
    g_pids = np.asarray(g_pids)
    q_camids = np.asarray(q_camids)
    g_camids = np.asarray(g_camids)

    num_q, num_g = indices.shape
    max_rank = min(max_rank, num_g)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc = []
    all_ap = []
    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]
        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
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
    return cmc_avg, float(np.mean(all_ap))


def score_vectors(qf, q_pids, q_camids, gf, g_pids, g_camids, device=torch.device("cpu")):
    cmc, m_ap = eval_reid_fast(qf, q_pids, q_camids, gf, g_pids, g_camids, device, max_rank=10)
    return {
        "rank1": round(float(cmc[0]) * 100, 2),
        "rank5": round(float(cmc[4]) * 100, 2),
        "rank10": round(float(cmc[9]) * 100, 2),
        "mAP": round(float(m_ap) * 100, 2),
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 74)
    print(f"FULL CROSS-DOMAIN ABLATION (Market-1501 -> DukeMTMC-reID) | device={device}")
    print("=" * 74)

    dm = DukeMTMC("DukeMTMC-reID", verbose=True)
    cfg_base = load_config("configs/phase1_baseline.yaml")
    test_tfm = build_transforms(cfg_base, is_train=False)
    mean, std = cfg_base["input"]["pixel_mean"], cfg_base["input"]["pixel_std"]

    bs = 128 if device.type == "cuda" else 32
    nw = 0
    q_loader = DataLoader(ReIDImageDataset(dm.query, test_tfm), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    g_loader = DataLoader(ReIDImageDataset(dm.gallery, test_tfm), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    results = []

    # 1. Phase 1: ResNet-50 Baseline
    t0 = time.time()
    cfg1 = load_config("configs/phase1_baseline.yaml")
    m1 = build_model(cfg1, num_classes=751).to(device)
    ck1 = torch.load("checkpoints/phase1_baseline.pth", map_location=device, weights_only=False)
    m1.load_state_dict(ck1["model"], strict=True)
    qf1, qp, qc = extract_single_vec(m1, q_loader, device, "baseline")
    gf1, gp, gc = extract_single_vec(m1, g_loader, device, "baseline")
    r1 = score_vectors(qf1, qp, qc, gf1, gp, gc, device)
    r1["phase"] = "Phase 1: ResNet-50 Baseline (CE)"
    results.append(r1)
    print(f"[Phase 1] {r1} ({time.time()-t0:.1f}s)")
    del m1; torch.cuda.empty_cache()

    # 2. Phase 2: Batch-Hard Triplet
    t0 = time.time()
    cfg2 = load_config("configs/phase2_triplet.yaml")
    m2 = build_model(cfg2, num_classes=751).to(device)
    ck2 = torch.load("checkpoints/phase2_triplet.pth", map_location=device, weights_only=False)
    m2.load_state_dict(ck2["model"], strict=True)
    qf2, _, _ = extract_single_vec(m2, q_loader, device, "triplet")
    gf2, _, _ = extract_single_vec(m2, g_loader, device, "triplet")
    r2 = score_vectors(qf2, qp, qc, gf2, gp, gc, device)
    r2["phase"] = "Phase 2: + Batch-Hard Triplet Loss"
    results.append(r2)
    print(f"[Phase 2] {r2} ({time.time()-t0:.1f}s)")
    del m2; torch.cuda.empty_cache()

    # 3. Phase 4: MGN (Config A/B/C)
    t0 = time.time()
    cfg4 = load_config("configs/phase4_mgn.yaml")
    m4 = build_model(cfg4, num_classes=751).to(device)
    ck4 = torch.load("checkpoints/phase4_mgn.pth", map_location=device, weights_only=False)
    m4.load_state_dict(ck4["model"], strict=True)
    q_mgn, _, _ = extract_mgn_branches(m4, q_loader, device)
    g_mgn, _, _ = extract_mgn_branches(m4, g_loader, device)
    for label, branches in [
        ("Phase 4A: MGN (Global Only)", ["global"]),
        ("Phase 4B: MGN (Global + Local)", ["global", "local"]),
        ("Phase 4C: MGN Fixed Fusion (1/1/1)", ["global", "local", "fine"]),
    ]:
        rm = score_vectors(fuse(q_mgn, branches), qp, qc, fuse(g_mgn, branches), gp, gc, device)
        rm["phase"] = label
        results.append(rm)
        print(f"[{label}] {rm}")

    # Also evaluate Phase 4C under 30-50% & 50-70% occlusion on DukeMTMC
    occ_comparison = []
    for occ_lbl, lo, hi in [("clean", 0.0, 0.0), ("30-50%", 0.3, 0.5), ("50-70%", 0.5, 0.7)]:
        if hi == 0.0:
            rm_occ = score_vectors(fuse(q_mgn, ["global", "local", "fine"]), qp, qc,
                                   fuse(g_mgn, ["global", "local", "fine"]), gp, gc, device)
        else:
            set_seed(42)
            occ = RectangleOcclusion(lo, hi, fill="mean", mean=mean, std=std)
            q_tfm_occ = T.Compose(list(test_tfm.transforms) + [occ])
            ql_occ = DataLoader(ReIDImageDataset(dm.query, q_tfm_occ), batch_size=bs, shuffle=False, num_workers=0)
            qm_occ, _, _ = extract_mgn_branches(m4, ql_occ, device)
            rm_occ = score_vectors(fuse(qm_occ, ["global", "local", "fine"]), qp, qc,
                                   fuse(g_mgn, ["global", "local", "fine"]), gp, gc, device)
        rm_occ["model"] = "Phase 4C: Fixed MGN"
        rm_occ["severity"] = occ_lbl
        occ_comparison.append(rm_occ)
        print(f"[Occ {occ_lbl} | Phase 4C Fixed] {rm_occ}")
    del m4; torch.cuda.empty_cache()

    # 4. Phase 5: Adaptive Reliability
    t0 = time.time()
    cfg5 = load_config("configs/phase5_reliability.yaml")
    m5 = build_model(cfg5, num_classes=751).to(device)
    ck5 = torch.load("checkpoints/phase5_reliability_sup.pth", map_location=device, weights_only=False)
    m5.load_state_dict(ck5["model"], strict=True)
    qf5, _, _ = extract_single_vec(m5, q_loader, device, "reliability")
    gf5, _, _ = extract_single_vec(m5, g_loader, device, "reliability")
    r5 = score_vectors(qf5, qp, qc, gf5, gp, gc, device)
    r5["phase"] = "Phase 5: + Adaptive Reliability (Sup.)"
    results.append(r5)
    print(f"[Phase 5] {r5} ({time.time()-t0:.1f}s)")
    del m5; torch.cuda.empty_cache()

    # 5. Phase 6: Domain Generalizable (GRL)
    t0 = time.time()
    cfg6 = load_config("configs/phase6_domain.yaml")
    m6 = build_model(cfg6, num_classes=751).to(device)
    ck6 = torch.load("checkpoints/phase6_domain_generalizable.pth", map_location=device, weights_only=False)
    m6.load_state_dict(ck6["model"], strict=True)
    qf6, _, _ = extract_single_vec(m6, q_loader, device, "domain")
    gf6, _, _ = extract_single_vec(m6, g_loader, device, "domain")
    r6 = score_vectors(qf6, qp, qc, gf6, gp, gc, device)
    r6["phase"] = "Phase 6: + Domain Generalization (GRL)"
    results.append(r6)
    print(f"[Phase 6] {r6} ({time.time()-t0:.1f}s)")

    # Phase 6 occlusion sweep
    for occ_lbl, lo, hi in [("clean", 0.0, 0.0), ("30-50%", 0.3, 0.5), ("50-70%", 0.5, 0.7)]:
        if hi == 0.0:
            rm6 = dict(r6)
        else:
            set_seed(42)
            occ = RectangleOcclusion(lo, hi, fill="mean", mean=mean, std=std)
            q_tfm_occ = T.Compose(list(test_tfm.transforms) + [occ])
            ql_occ = DataLoader(ReIDImageDataset(dm.query, q_tfm_occ), batch_size=bs, shuffle=False, num_workers=0)
            q6_occ, _, _ = extract_single_vec(m6, ql_occ, device, "domain")
            rm6 = score_vectors(q6_occ, qp, qc, gf6, gp, gc, device)
        rm6["model"] = "Phase 6: Adaptive + DG (Ours)"
        rm6["severity"] = occ_lbl
        occ_comparison.append(rm6)
        print(f"[Occ {occ_lbl} | Phase 6 Ours] {rm6}")

    os.makedirs("experiments", exist_ok=True)
    out = {
        "source_train": "Market-1501",
        "target_eval": "DukeMTMC-reID (2,228 query / 17,661 gallery)",
        "cross_domain_ablation": results,
        "occlusion_comparison_dukemtmc": occ_comparison,
    }
    with open("experiments/full_dukemtmc_ablation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved verified full ablation results -> experiments/full_dukemtmc_ablation.json")


if __name__ == "__main__":
    main()
