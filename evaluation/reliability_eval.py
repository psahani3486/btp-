"""Evaluation helpers comparing fixed equal fusion vs learned reliability weights."""

import numpy as np
import torch
from tqdm import tqdm

from .metrics import eval_market1501
from .evaluator import distmat_from_features
from .mgn_eval import fuse

@torch.no_grad()
def extract_reliability_features(model, loader, device, use_amp=False, desc="extract"):
    """Extract per-branch embeddings, predicted reliability weights, PIDs, and camIDs."""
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
    """Convert `(N, B)` weight tensor into `{branch_name: (N,)}` dictionary."""
    return {b: weights[:, i] for i, b in enumerate(branch_names)}

def score_fixed_vs_adaptive(branch_names,
                            q_feats, q_weights, q_pids, q_camids,
                            g_feats, g_weights, g_pids, g_camids):
    """Evaluate both equal-weight (`fixed`) and reliability-weighted (`adaptive`) fusion."""
    out = {}

    qf = fuse(q_feats, branch_names, weights=None)
    gf = fuse(g_feats, branch_names, weights=None)
    cmc, mAP = eval_market1501(distmat_from_features(qf, gf),
                               q_pids, g_pids, q_camids, g_camids)
    out["fixed"] = {"rank1": float(cmc[0]), "rank5": float(cmc[4]),
                    "rank10": float(cmc[9]), "mAP": float(mAP)}

    qf = fuse(q_feats, branch_names, weights=_weights_dict(branch_names, q_weights))
    gf = fuse(g_feats, branch_names, weights=_weights_dict(branch_names, g_weights))
    cmc, mAP = eval_market1501(distmat_from_features(qf, gf),
                               q_pids, g_pids, q_camids, g_camids)
    out["adaptive"] = {"rank1": float(cmc[0]), "rank5": float(cmc[4]),
                       "rank10": float(cmc[9]), "mAP": float(mAP)}
    return out
