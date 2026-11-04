"""
Feature extraction + retrieval evaluation.

Pipeline:
  1. Run the model over the query and gallery loaders to get one feature vector
     per image (the model returns the retrieval feature in eval mode).
  2. L2-normalise features, then build a query x gallery distance matrix.
  3. Score with the Market-1501 protocol (evaluation/metrics.py).

Also exposes extract_features() so the retrieval-visualisation script can reuse
exactly the same features the metrics were computed from.
"""

import numpy as np
import torch
from tqdm import tqdm

from .metrics import eval_market1501


@torch.no_grad()
def extract_features(model, loader, device, use_amp=False, desc="extract"):
    """
    Returns:
        feats  : FloatTensor [N, feat_dim]  (on CPU, NOT yet normalised)
        pids   : np.ndarray  [N]
        camids : np.ndarray  [N]
        paths  : list[str]   length N
    """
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
    """
    Squared Euclidean distance matrix between L2-normalised features.
    With unit-norm vectors this is a monotonic function of cosine distance, so
    the ranking is identical to cosine similarity ranking.

    qf : [num_q, d]   gf : [num_g, d]   ->  [num_q, num_g]
    """
    m, n = qf.size(0), gf.size(0)
    # ||q - g||^2 = ||q||^2 + ||g||^2 - 2 q.g
    distmat = (
        torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n)
        + torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    )
    distmat.addmm_(qf, gf.t(), beta=1, alpha=-2)
    return distmat


def distmat_from_features(qf, gf):
    """
    L2-normalise query/gallery features and return a numpy distance matrix.
    Exposed so multi-condition sweeps (e.g. the occlusion experiment) can extract
    the gallery once and reuse it across many query sets.
    """
    qf = torch.nn.functional.normalize(qf, p=2, dim=1)
    gf = torch.nn.functional.normalize(gf, p=2, dim=1)
    return _euclidean_distmat(qf, gf).numpy()


def evaluate(model, query_loader, gallery_loader, device, use_amp=False,
             return_cache=False):
    """
    Run a full evaluation.

    Returns a dict with keys: 'rank1','rank5','rank10','mAP','cmc'.
    If return_cache=True, also returns a dict of the raw features/labels/paths
    and the distance matrix (used by the retrieval visualiser).
    """
    qf, q_pids, q_camids, q_paths = extract_features(
        model, query_loader, device, use_amp, desc="query feats")
    gf, g_pids, g_camids, g_paths = extract_features(
        model, gallery_loader, device, use_amp, desc="gallery feats")

    # L2-normalise so distance == cosine ranking.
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
