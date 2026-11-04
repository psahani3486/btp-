"""
Market-1501 evaluation metrics: CMC (Rank-k) and mAP.

This implements the STANDARD Market-1501 evaluation protocol (the same logic as
the widely used torchreid / official evaluation). Getting this exactly right is
essential for research integrity, so the junk-removal rule is implemented
explicitly and documented.

Protocol, per query:
  1. Sort gallery images by ascending distance to the query.
  2. Remove gallery images that share BOTH the query's identity AND the query's
     camera. Re-ID is a CROSS-camera task: matching a person to another shot of
     themselves from the SAME camera is trivial and would inflate the score, so
     those "easy"/junk matches are discarded. (Junk id == -1 was already dropped
     at load time, so none remain here.)
  3. Over the remaining ranked list, a hit is a gallery image with the same
     identity as the query.

Definitions:
  * CMC (Cumulative Matching Characteristic): CMC[k] = fraction of queries whose
    FIRST correct match appears within the top-(k+1) results. CMC[0] = Rank-1.
  * AP  (Average Precision) for one query = area under its precision-recall
    curve. mAP = mean AP over all valid queries. mAP rewards finding ALL correct
    matches, not just the first one, so it is the stricter, more informative
    metric for Re-ID.
"""

import numpy as np


def eval_market1501(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """
    Args:
        distmat  : [num_query, num_gallery] distance matrix (smaller = closer).
        q_pids   : [num_query]   query identity labels.
        g_pids   : [num_gallery] gallery identity labels.
        q_camids : [num_query]   query camera ids.
        g_camids : [num_gallery] gallery camera ids.
        max_rank : how many CMC ranks to return.

    Returns:
        cmc : np.ndarray [max_rank]  (cmc[0]=Rank-1, cmc[4]=Rank-5, ...)
        mAP : float
    """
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

    # For each query, gallery indices ordered by increasing distance.
    indices = np.argsort(distmat, axis=1)
    # matches[i, r] = 1 if the r-th ranked gallery for query i has the same pid.
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc = []
    all_AP = []
    num_valid_q = 0.0

    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        order = indices[q_idx]
        # junk: same identity AND same camera as the query -> discard.
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)

        raw_cmc = matches[q_idx][keep]     # binary hits over the kept ranking
        if not np.any(raw_cmc):
            # This query has no valid cross-camera match in the gallery; skip it
            # (does not count toward the averaged metrics).
            continue

        cmc = raw_cmc.cumsum()
        cmc[cmc > 1] = 1                    # 1 from the first hit onward
        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.0

        # Average Precision for this query.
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
