"""
Post-processing retrieval enhancements (zero retraining required):
  1. k-Reciprocal Re-Ranking (Zhong et al., CVPR 2017)
  2. Horizontal Flip Test-Time Augmentation (Flip-TTA)
"""

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_features_tta(model, loader, device, kind="domain", use_amp=True, flip_tta=True):
    """
    Extract L2-normalized retrieval features with optional horizontal flip TTA.

    Args:
        model    : trained Re-ID model in eval mode.
        loader   : DataLoader yielding dicts with 'image', 'person_id', 'camera_id'.
        device   : torch.device.
        kind     : 'baseline' | 'triplet' | 'mgn' | 'reliability' | 'domain'.
        use_amp  : use float16 autocast on CUDA.
        flip_tta : average original and horizontally flipped embeddings.
    """
    model.eval()
    feats, pids, camids = [], [], []

    def _forward_vec(x):
        out = model(x)
        if kind in ("baseline", "triplet"):
            vec = out
        elif kind == "mgn":
            normed = [F.normalize(out[b].float(), p=2, dim=1) for b in model.branch_names]
            vec = sum(normed) / len(normed)
        elif kind in ("reliability", "domain"):
            vec = out["fused"]
        else:
            raise ValueError(f"[extract_features_tta] Unknown kind '{kind}'")
        return F.normalize(vec.float(), p=2, dim=1)

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
            v1 = _forward_vec(imgs)
            if flip_tta:
                v2 = _forward_vec(torch.flip(imgs, dims=[3]))
                vec = F.normalize(0.5 * (v1 + v2), p=2, dim=1)
            else:
                vec = v1
        feats.append(vec.cpu())
        pids.append(batch["person_id"].numpy())
        camids.append(batch["camera_id"].numpy())

    return torch.cat(feats, dim=0), np.concatenate(pids), np.concatenate(camids)


def _pairwise_sq_euclidean(feat_tensor, device=None):
    """Compute [N, N] squared Euclidean distance matrix on unit-norm features."""
    if device is not None and device.type == "cuda":
        x = F.normalize(feat_tensor.to(device), p=2, dim=1)
        sim = x @ x.t()
        dist = (2.0 - 2.0 * sim).clamp(min=0.0).cpu().numpy()
    else:
        x = F.normalize(feat_tensor.float(), p=2, dim=1)
        sim = x @ x.t()
        dist = (2.0 - 2.0 * sim).clamp(min=0.0).numpy()
    return dist.astype(np.float32)


def k_reciprocal_rerank(q_feats, g_feats, k1=20, k2=6, lambda_value=0.3, device=None):
    """
    k-Reciprocal Re-Ranking (Zhong et al., CVPR 2017).

    Combines original Euclidean/cosine distance with Jaccard distance computed
    over k-reciprocal nearest-neighbor sets across the combined query+gallery pool.

    Args:
        q_feats      : Tensor [num_q, D]
        g_feats      : Tensor [num_g, D]
        k1           : initial k-reciprocal neighborhood size (default 20)
        k2           : local query expansion neighborhood size (default 6)
        lambda_value : weight on original distance in [0, 1] (default 0.3)
        device       : optional torch.device for fast pairwise distance

    Returns:
        final_dist   : np.ndarray [num_q, num_g] re-ranked distance matrix
    """
    if isinstance(q_feats, np.ndarray):
        q_feats = torch.from_numpy(q_feats)
    if isinstance(g_feats, np.ndarray):
        g_feats = torch.from_numpy(g_feats)

    num_q = q_feats.size(0)
    num_g = g_feats.size(0)
    all_num = num_q + num_g

    all_feats = torch.cat([q_feats, g_feats], dim=0)
    original_dist = _pairwise_sq_euclidean(all_feats, device=device)

    # Normalize each row by its max distance (official Zhong et al. convention)
    col_max = np.max(original_dist, axis=0, keepdims=True)
    col_max[col_max == 0] = 1.0
    original_dist = original_dist / col_max
    original_dist = np.transpose(original_dist).astype(np.float32)

    k_top = min(all_num, max(k1 + 1, k2))
    if all_num <= k_top + 1:
        initial_rank = np.argsort(original_dist, axis=1).astype(np.int32)
    else:
        initial_rank = np.argpartition(original_dist, range(1, k_top))[:, :k_top]
        row_idx = np.arange(all_num)[:, None]
        top_d = original_dist[row_idx, initial_rank]
        initial_rank = initial_rank[row_idx, np.argsort(top_d, axis=1)]

    # Need full initial_rank up to max(k1+1, k2) for expansion; compute full argsort if k2 > k1
    V = np.zeros((all_num, all_num), dtype=np.float32)

    for i in range(all_num):
        forward_k_neigh_index = initial_rank[i, : k1 + 1]
        backward_k_neigh_index = initial_rank[forward_k_neigh_index, : k1 + 1]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]
        k_reciprocal_expansion_index = k_reciprocal_index

        for candidate in k_reciprocal_index:
            candidate_forward = initial_rank[candidate, : int(np.around(k1 / 2)) + 1]
            candidate_backward = initial_rank[candidate_forward, : int(np.around(k1 / 2)) + 1]
            fi_c = np.where(candidate_backward == candidate)[0]
            candidate_k_reciprocal = candidate_forward[fi_c]
            if len(np.intersect1d(candidate_k_reciprocal, k_reciprocal_index)) > 2.0 / 3.0 * len(candidate_k_reciprocal):
                k_reciprocal_expansion_index = np.append(k_reciprocal_expansion_index, candidate_k_reciprocal)

        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)

    original_dist = original_dist[:num_q, :]

    if k2 > 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe
        del V_qe

    invIndex = [np.where(V[:, i] != 0)[0] for i in range(all_num)]

    jaccard_dist = np.zeros((num_q, all_num), dtype=np.float32)
    for i in range(num_q):
        temp_min = np.zeros((1, all_num), dtype=np.float32)
        indNonZero = np.where(V[i, :] != 0)[0]
        indImages = [invIndex[ind] for ind in indNonZero]
        for j, idx in enumerate(indNonZero):
            temp_min[0, indImages[j]] += np.minimum(V[i, idx], V[indImages[j], idx])
        jaccard_dist[i] = 1.0 - temp_min / (2.0 - temp_min)

    final_dist = jaccard_dist * (1.0 - lambda_value) + original_dist * lambda_value
    return final_dist[:, num_q:]


@torch.no_grad()
def alpha_query_expansion(q_feats, g_feats, top_k=10, alpha=3.0, device=None):
    """
    Alpha-Query Expansion (Radenovic et al., TPAMI 2018) over the joint pool.

    Each L2-normalized embedding is updated as the similarity^alpha-weighted
    average of its top-k nearest neighbors in [query + gallery], reinforcing
    consistent cross-camera identity cues with zero retraining.
    """
    if isinstance(q_feats, np.ndarray):
        q_feats = torch.from_numpy(q_feats)
    if isinstance(g_feats, np.ndarray):
        g_feats = torch.from_numpy(g_feats)

    num_q = q_feats.size(0)
    work_dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    all_feats = F.normalize(torch.cat([q_feats, g_feats], dim=0).float().to(work_dev), p=2, dim=1)

    k = min(max(int(top_k), 1), all_feats.size(0))
    sim = all_feats @ all_feats.t()
    top_sim, top_idx = torch.topk(sim, k=k, dim=1, largest=True, sorted=True)
    del sim
    weights = top_sim.clamp(min=0.0).pow(alpha).unsqueeze(-1)  # [N, k, 1]
    expanded = (weights * all_feats[top_idx]).sum(dim=1)
    expanded = F.normalize(expanded, p=2, dim=1).cpu()
    return expanded[:num_q], expanded[num_q:]
