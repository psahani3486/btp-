"""Feature extraction and Rank-K / mAP evaluation for baseline Re-ID models."""

import numpy as np
import torch
from tqdm import tqdm

from .metrics import eval_market1501

@torch.no_grad()
def extract_features(model, loader, device, use_amp=False, desc="extract"):
    """Extract embedding tensors, person IDs, camera IDs, and image paths from `loader`."""
    model.eval()
    feats, pids, camids, paths = [], [], [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            f = model(imgs)
        feats.append(f.float().cpu())
        pids.append(batch["person_id"].numpy())
        camids.append(batch["camera_id"].numpy())
        paths.extend(list(batch["path"]))

    feats = torch.cat(feats, dim=0)
    pids = np.concatenate(pids)
    camids = np.concatenate(camids)
    return feats, pids, camids, paths

def _euclidean_distmat(qf, gf):
    """Compute squared Euclidean distance matrix of shape (Q, G)."""
    m, n = qf.size(0), gf.size(0)

    distmat = (
        torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n)
        + torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    )
    distmat.addmm_(qf, gf.t(), beta=1, alpha=-2)
    return distmat

def distmat_from_features(qf, gf):
    """L2-normalize query/gallery features and return pairwise Euclidean distance matrix."""
    qf = torch.nn.functional.normalize(qf, p=2, dim=1)
    gf = torch.nn.functional.normalize(gf, p=2, dim=1)
    return _euclidean_distmat(qf, gf).numpy()

def evaluate(model, query_loader, gallery_loader, device, use_amp=False,
             return_cache=False):
    """Evaluate `model` on query/gallery loaders and return Rank-1/5/10 and mAP."""
    qf, q_pids, q_camids, q_paths = extract_features(
        model, query_loader, device, use_amp, desc="query feats")
    gf, g_pids, g_camids, g_paths = extract_features(
        model, gallery_loader, device, use_amp, desc="gallery feats")

    qf = torch.nn.functional.normalize(qf, p=2, dim=1)
    gf = torch.nn.functional.normalize(gf, p=2, dim=1)

    distmat = _euclidean_distmat(qf, gf).numpy()
    cmc, mAP = eval_market1501(distmat, q_pids, g_pids, q_camids, g_camids)

    results = {
        "rank1": float(cmc[0]),
        "rank5": float(cmc[4]),
        "rank10": float(cmc[9]),
        "mAP": mAP,
        "cmc": cmc,
    }

    if return_cache:
        cache = {
            "distmat": distmat,
            "q_pids": q_pids, "g_pids": g_pids,
            "q_camids": q_camids, "g_camids": g_camids,
            "q_paths": q_paths, "g_paths": g_paths,
        }
        return results, cache
    return results
