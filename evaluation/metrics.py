"""Standard Market-1501 / DukeMTMC-reID CMC and mAP evaluation metrics."""

import numpy as np

def eval_market1501(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """Compute CMC curve and mAP, excluding same-PID same-camera gallery distractors."""
    distmat = np.asarray(distmat)
    q_pids = np.asarray(q_pids)
    g_pids = np.asarray(g_pids)
    q_camids = np.asarray(q_camids)
    g_camids = np.asarray(g_camids)

    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
        print(f"[eval] Note: gallery ({num_g}) smaller than max_rank; "
              f"using max_rank={num_g}")

    indices = np.argsort(distmat, axis=1)

    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc = []
    all_AP = []
    num_valid_q = 0.0

    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        order = indices[q_idx]

        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)

        raw_cmc = matches[q_idx][keep]
        if not np.any(raw_cmc):

            continue

        cmc = raw_cmc.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.0

        num_rel = raw_cmc.sum()
        tmp_cmc = raw_cmc.cumsum()
        precision_at_hits = [x / (i + 1.0) for i, x in enumerate(tmp_cmc)]
        precision_at_hits = np.asarray(precision_at_hits) * raw_cmc
        AP = precision_at_hits.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, \
        "[eval] No valid queries — every query identity is absent from the gallery."

    cmc = np.asarray(all_cmc).astype(np.float32).sum(axis=0) / num_valid_q
    mAP = float(np.mean(all_AP))
    return cmc, mAP
