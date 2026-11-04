"""
Evaluation helpers for the multi-granular model (Phase 4).

The MGN model returns a dict of per-branch embeddings {global, local, fine}.
These helpers:
  * extract those per-branch embeddings for a whole loader,
  * fuse a chosen subset of branches (fixed equal-weight fusion of L2-normalised
    embeddings — the exact form Phase 5 will make adaptive), and
  * score any fusion config with the Market-1501 protocol.

Fusion configs used for the A/B/C ablation:
    A: [global]                 (global only)
    B: [global, local]          (global + local)
    C: [global, local, fine]    (global + local + fine)
"""

import numpy as np
import torch
from tqdm import tqdm

from .metrics import eval_market1501
from .evaluator import distmat_from_features


FUSION_CONFIGS = {
    "A_global": ["global"],
    "B_global_local": ["global", "local"],
    "C_global_local_fine": ["global", "local", "fine"],
}


@torch.no_grad()
def extract_mgn_features(model, loader, device, use_amp=False, desc="extract"):
    """
    Returns:
        feats  : dict{branch: FloatTensor [N, D]} (CPU, un-normalised)
        pids   : np.ndarray [N]
        camids : np.ndarray [N]
    """
    model.eval()
    branch_feats = {b: [] for b in model.branch_names}
    pids, camids = [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            embs = model(imgs)
        for b in branch_feats:
            branch_feats[b].append(embs[b].float().cpu())
        pids.append(batch["person_id"].numpy())
        camids.append(batch["camera_id"].numpy())

    feats = {b: torch.cat(v, dim=0) for b, v in branch_feats.items()}
    return feats, np.concatenate(pids), np.concatenate(camids)


def fuse(feats, branches, weights=None):
    """
    Fixed/weighted fusion: L2-normalise each selected branch, (weight,) sum.

    Args:
        feats    : dict{branch: [N, D]}.
        branches : list of branch names to fuse.
        weights  : optional dict{branch: [N] or scalar}. Default: equal weights.

    Returns:
        fused : [N, D]  (summed; the distance function normalises again).
    """
    fused = None
    for b in branches:
        f = torch.nn.functional.normalize(feats[b], p=2, dim=1)
        if weights is not None:
            w = weights[b]
            w = w.view(-1, 1) if torch.is_tensor(w) else w
            f = f * w
        fused = f if fused is None else fused + f
    return fused


def evaluate_configs(q_feats, q_pids, q_camids, g_feats, g_pids, g_camids,
                     configs=FUSION_CONFIGS):
    """Score every fusion config; returns {config_name: metrics dict}."""
    out = {}
    for name, branches in configs.items():
        qf = fuse(q_feats, branches)
        gf = fuse(g_feats, branches)
        distmat = distmat_from_features(qf, gf)
        cmc, mAP = eval_market1501(distmat, q_pids, g_pids, q_camids, g_camids)
        out[name] = {"branches": branches, "rank1": float(cmc[0]),
                     "rank5": float(cmc[4]), "rank10": float(cmc[9]),
                     "mAP": float(mAP)}
    return out


def evaluate_mgn(model, query_loader, gallery_loader, device, use_amp=False,
                 configs=FUSION_CONFIGS):
    """Extract MGN features for both splits and score all fusion configs."""
    qf, q_pids, q_camids = extract_mgn_features(model, query_loader, device,
                                                use_amp, desc="query feats")
    gf, g_pids, g_camids = extract_mgn_features(model, gallery_loader, device,
                                                use_amp, desc="gallery feats")
    return evaluate_configs(qf, q_pids, q_camids, gf, g_pids, g_camids, configs)
