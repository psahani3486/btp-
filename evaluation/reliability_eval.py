"""
Evaluation helpers for the Phase-5 reliability estimator.

The estimator produces, per image, both the three branch embeddings and a
learned reliability weight vector R = [Rg, Rl, Rf]. These helpers let us compare,
on identical features, two fusion rules:

    FIXED    : equal weights (1/1/1) -> Phase-4 config C (the baseline).
    ADAPTIVE : the model's per-image learned weights R (Phase 5).

Both reuse the same `fuse()` (L2-normalise each branch, weight, sum) so the only
difference being measured is the weighting, nothing else. We also return the raw
weights so the eval script can report how R shifts as occlusion increases.
"""

import numpy as np
import torch
from tqdm import tqdm

from .metrics import eval_market1501
from .evaluator import distmat_from_features
from .mgn_eval import fuse


@torch.no_grad()
def extract_reliability_features(model, loader, device, use_amp=False, desc="extract"):
    """
    Returns:
        feats   : dict{branch: FloatTensor [N, D]} (CPU, un-normalised).
        weights : FloatTensor [N, 3] (CPU) -- learned per-image reliability.
        pids    : np.ndarray [N]
        camids  : np.ndarray [N]
    """
    model.eval()
    branch_feats = {b: [] for b in model.branch_names}
    weights, pids, camids = [], [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            out = model(imgs)
        for b in branch_feats:
            branch_feats[b].append(out["embs"][b].float().cpu())
        weights.append(out["weights"].float().cpu())
        pids.append(batch["person_id"].numpy())
        camids.append(batch["camera_id"].numpy())

    feats = {b: torch.cat(v, dim=0) for b, v in branch_feats.items()}
    return (feats, torch.cat(weights, dim=0),
            np.concatenate(pids), np.concatenate(camids))


def _weights_dict(branch_names, weights):
    """[N, 3] tensor -> dict{branch: [N]} for fuse()."""
    return {b: weights[:, i] for i, b in enumerate(branch_names)}


def score_fixed_vs_adaptive(branch_names,
                            q_feats, q_weights, q_pids, q_camids,
                            g_feats, g_weights, g_pids, g_camids):
    """
    Score both fusion rules on the same features.

    Returns {"fixed": metrics, "adaptive": metrics}, each with
    rank1/rank5/rank10/mAP.
    """
    out = {}

    # FIXED: equal weights (weights=None -> fuse uses 1/1/1).
    qf = fuse(q_feats, branch_names, weights=None)
    gf = fuse(g_feats, branch_names, weights=None)
    cmc, mAP = eval_market1501(distmat_from_features(qf, gf),
                               q_pids, g_pids, q_camids, g_camids)
    out["fixed"] = {"rank1": float(cmc[0]), "rank5": float(cmc[4]),
                    "rank10": float(cmc[9]), "mAP": float(mAP)}

    # ADAPTIVE: per-image learned weights.
    qf = fuse(q_feats, branch_names, weights=_weights_dict(branch_names, q_weights))
    gf = fuse(g_feats, branch_names, weights=_weights_dict(branch_names, g_weights))
    cmc, mAP = eval_market1501(distmat_from_features(qf, gf),
                               q_pids, g_pids, q_camids, g_camids)
    out["adaptive"] = {"rank1": float(cmc[0]), "rank5": float(cmc[4]),
                       "rank10": float(cmc[9]), "mAP": float(mAP)}
    return out
