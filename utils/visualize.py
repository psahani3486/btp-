"""
Visualisation helpers for Phase 0.

  - save_sample_grid: pull one batch from a DataLoader, un-normalise the images
    back to viewable pixels, and save a labelled grid PNG. This is the visual
    sanity check that preprocessing produced sensible images.

  - save_split_statistics_plot: bar charts of images-per-camera and a histogram
    of images-per-identity for the train split.
"""

import os

import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")            # non-interactive backend: save files, no window
import matplotlib.pyplot as plt


def _denormalise(img_tensor, mean, std):
    """
    Undo Normalize so pixels are viewable again.

    img_tensor : FloatTensor [3, H, W] (already normalised).
    returns    : numpy array [H, W, 3] in [0, 1].
    """
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    img = img_tensor.cpu() * std + mean          # reverse (x-mean)/std
    img = img.clamp(0, 1)
    return img.permute(1, 2, 0).numpy()          # CHW -> HWC


def save_sample_grid(loader, cfg, out_path, n=8):
    """
    Save a grid of `n` sample images from one batch, labelled with pid/camid.

    Args:
        loader   : a DataLoader yielding the project's batch dict.
        cfg      : config dict (for the normalisation constants).
        out_path : where to save the PNG.
        n        : number of samples to show.
    """
    batch = next(iter(loader))
    images = batch["image"]
    pids = batch["person_id"]
    camids = batch["camera_id"]

    n = min(n, images.size(0))
    mean = cfg["input"]["pixel_mean"]
    std = cfg["input"]["pixel_std"]

    cols = min(n, 8)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 3.2 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")
        if i < n:
            img = _denormalise(images[i], mean, std)
            ax.imshow(img)
            ax.set_title(f"pid {int(pids[i])}\ncam {int(camids[i])}", fontsize=9)

    fig.suptitle("Phase 0 — sample batch (after preprocessing)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_retrieval_grid(cache, out_path, num_queries=6, topk=10, seed=0):
    """
    Visualise retrieval results: each row is one query followed by its top-K
    ranked gallery images. Correct matches get a GREEN border, wrong ones RED.

    The Market-1501 junk rule is applied per query (same-id + same-camera
    gallery images are skipped), so the ranking shown matches how the metrics
    are actually scored.

    Args:
        cache : dict returned by evaluate(..., return_cache=True).
        out_path : PNG path.
        num_queries : how many query rows to draw.
        topk : how many retrieved gallery images per row.
        seed : RNG seed for which queries are sampled.
    """
    distmat = cache["distmat"]
    q_pids, g_pids = cache["q_pids"], cache["g_pids"]
    q_camids, g_camids = cache["q_camids"], cache["g_camids"]
    q_paths, g_paths = cache["q_paths"], cache["g_paths"]

    rng = np.random.RandomState(seed)
    num_q = distmat.shape[0]
    chosen = rng.choice(num_q, size=min(num_queries, num_q), replace=False)

    fig, axes = plt.subplots(
        len(chosen), topk + 1, figsize=(1.4 * (topk + 1), 2.6 * len(chosen))
    )
    if len(chosen) == 1:
        axes = axes[np.newaxis, :]

    for row, q_idx in enumerate(chosen):
        q_pid, q_cam = q_pids[q_idx], q_camids[q_idx]

        # rank gallery, then drop same-id+same-camera junk (as in scoring).
        order = np.argsort(distmat[q_idx])
        keep = ~((g_pids[order] == q_pid) & (g_camids[order] == q_cam))
        ranked = order[keep]

        # query cell
        ax = axes[row, 0]
        ax.imshow(Image.open(q_paths[q_idx]).convert("RGB"))
        ax.set_title(f"query\npid {int(q_pid)}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("black"); s.set_linewidth(1)

        # top-k gallery cells
        for k in range(topk):
            ax = axes[row, k + 1]
            g_idx = ranked[k]
            ax.imshow(Image.open(g_paths[g_idx]).convert("RGB"))
            correct = (g_pids[g_idx] == q_pid)
            color = "#2ca02c" if correct else "#d62728"    # green / red
            ax.set_title(f"{k+1}", fontsize=8, color=color)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(color); s.set_linewidth(3)

    fig.suptitle("Retrieval: query (left) -> top-K gallery "
                 "(green=correct, red=wrong)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_occlusion_examples_grid(query_data, cfg, buckets, out_path,
                                 num_examples=6, seed=0, fill="mean"):
    """
    Show the SAME few query images at each occlusion severity so we can eyeball
    that the occlusion pipeline behaves sensibly (rows = severity, cols = image).

    Args:
        query_data : list[(path, pid, camid)] (the query split).
        cfg        : config dict (for input size / normalisation).
        buckets    : list of (label, min_frac, max_frac).
        out_path   : PNG path.
    """
    import random as _random
    import torchvision.transforms as T
    from data.occlusion import RectangleOcclusion

    h, w = cfg["input"]["height"], cfg["input"]["width"]
    mean, std = cfg["input"]["pixel_mean"], cfg["input"]["pixel_std"]
    base = T.Compose([T.Resize((h, w)), T.ToTensor(), T.Normalize(mean, std)])

    rng = np.random.RandomState(seed)
    chosen = rng.choice(len(query_data), size=min(num_examples, len(query_data)),
                        replace=False)

    rows, cols = len(buckets), len(chosen)
    fig, axes = plt.subplots(rows, cols, figsize=(1.7 * cols, 2.8 * rows))
    axes = np.array(axes).reshape(rows, cols)

    for r, (label, lo, hi) in enumerate(buckets):
        occ = RectangleOcclusion(lo, hi, fill=fill, mean=mean, std=std)
        for c, q_idx in enumerate(chosen):
            path = query_data[q_idx][0]
            _random.seed(seed * 1000 + r * 100 + c)   # deterministic placement
            img = base(Image.open(path).convert("RGB"))
            img = occ(img)
            ax = axes[r, c]
            ax.imshow(_denormalise(img, mean, std))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=10)

    fig.suptitle("Phase 3 — synthetic occlusion by severity "
                 "(rows = severity, same queries per column)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_occlusion_curve(results, out_path):
    """
    Plot Rank-1 and mAP vs occlusion severity.

    Args:
        results : list of dicts with keys 'label','rank1','mAP' in severity order.
        out_path : PNG path.
    """
    labels = [r["label"] for r in results]
    x = list(range(len(labels)))
    rank1 = [r["rank1"] * 100 for r in results]
    mAP = [r["mAP"] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, rank1, "o-", color="#4C72B0", label="Rank-1")
    ax.plot(x, mAP, "s-", color="#C44E52", label="mAP")
    for xi, y in zip(x, rank1):
        ax.annotate(f"{y:.1f}", (xi, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#4C72B0")
    for xi, y in zip(x, mAP):
        ax.annotate(f"{y:.1f}", (xi, y), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=8, color="#C44E52")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("Occlusion severity (fraction of query image covered)")
    ax.set_ylabel("Performance (%)")
    ax.set_title("Phase 3 — Re-ID performance vs occlusion severity")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_mgn_occlusion_curves(results_by_config, out_path, metric="rank1"):
    """
    One line per fusion config, showing `metric` vs occlusion severity.

    Args:
        results_by_config : dict{config_name: [ {label, rank1, mAP}, ... ]}
                            (each list in severity order).
        metric : 'rank1' or 'mAP'.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    markers = {"A_global": "o-", "B_global_local": "s-", "C_global_local_fine": "^-"}
    nice = {"A_global": "A: global", "B_global_local": "B: global+local",
            "C_global_local_fine": "C: global+local+fine"}
    labels = None
    for cfg_name, rows in results_by_config.items():
        labels = [r["label"] for r in rows]
        y = [r[metric] * 100 for r in rows]
        ax.plot(range(len(labels)), y, markers.get(cfg_name, "o-"),
                label=nice.get(cfg_name, cfg_name))
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_xlabel("Occlusion severity (fraction of query image covered)")
    ax.set_ylabel(f"{'Rank-1' if metric == 'rank1' else 'mAP'} (%)")
    ax.set_title(f"Phase 4 — {'Rank-1' if metric=='rank1' else 'mAP'} vs occlusion, by granularity")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_fixed_vs_adaptive_curves(results, out_path, metric="rank1"):
    """
    Phase 5: compare FIXED (equal-weight) vs ADAPTIVE (learned-weight) fusion,
    plotting `metric` vs occlusion severity as two lines on one axis.

    Args:
        results : list of dicts in severity order, each
                  {label, fixed:{rank1,mAP,...}, adaptive:{rank1,mAP,...}}.
        metric  : 'rank1' or 'mAP'.
    """
    labels = [r["label"] for r in results]
    x = list(range(len(labels)))
    fixed = [r["fixed"][metric] * 100 for r in results]
    adaptive = [r["adaptive"][metric] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(x, fixed, "s--", color="#999999", label="fixed (equal 1/1/1)")
    ax.plot(x, adaptive, "o-", color="#4C72B0", label="adaptive (learned R)")
    for xi, yf, ya in zip(x, fixed, adaptive):
        ax.annotate(f"{ya:.1f}", (xi, ya), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#4C72B0")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("Occlusion severity (fraction of query image covered)")
    ax.set_ylabel(f"{'Rank-1' if metric == 'rank1' else 'mAP'} (%)")
    ax.set_title(f"Phase 5 - {'Rank-1' if metric == 'rank1' else 'mAP'} vs occlusion: "
                 f"fixed vs adaptive fusion")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_reliability_weights_curve(weights_by_severity, branch_names, out_path):
    """
    Phase 5: plot the mean learned reliability weight for each granularity
    (Rg/Rl/Rf) vs occlusion severity. The thesis prediction is that weight shifts
    away from global toward local/fine as occlusion increases.

    Args:
        weights_by_severity : list of dicts in severity order,
                              {label, weights:[wg, wl, wf]}.
        branch_names        : ["global","local","fine"] (for legend/order).
    """
    labels = [r["label"] for r in weights_by_severity]
    x = list(range(len(labels)))
    markers = ["o", "s", "^"]
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    n = len(branch_names)
    # Draw with DESCENDING marker size and white edges so that when two branches
    # take (nearly) identical values -- e.g. the collapse case where global and
    # local both sit at ~0 -- the larger marker underneath still peeks around the
    # smaller one on top, keeping every line visible.
    for i, b in enumerate(branch_names):
        y = [r["weights"][i] for r in weights_by_severity]
        ax.plot(x, y, marker=markers[i % len(markers)], linestyle="-", lw=2.0,
                color=colors[i % len(colors)], alpha=0.9,
                markersize=9 - 2.0 * i, markeredgecolor="white",
                markeredgewidth=0.8, zorder=3 + i, label=f"R_{b}")
    ax.axhline(1.0 / n, color="#999999", ls=":", lw=1.2, zorder=1,
               label=f"uniform (1/{n})")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    # Small margin so lines at exactly 0.0 or 1.0 are not hidden under the axes.
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Occlusion severity (fraction of query image covered)")
    ax.set_ylabel("Mean learned reliability weight (query set)")
    ax.set_title("Phase 5 - how learned reliability shifts as occlusion grows")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_split_statistics_plot(dm, out_path):
    """
    Save dataset statistics figures for the train split:
      (left)  images per camera
      (right) histogram of images per identity

    Args:
        dm       : a Market1501 instance.
        out_path : where to save the PNG.
    """
    # images per camera (train)
    cam_counts = {}
    id_counts = {}
    for _, pid, camid in dm.train:
        cam_counts[camid] = cam_counts.get(camid, 0) + 1
        id_counts[pid] = id_counts.get(pid, 0) + 1

    cams = sorted(cam_counts.keys())
    cam_vals = [cam_counts[c] for c in cams]
    imgs_per_id = list(id_counts.values())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.bar([f"cam {c}" for c in cams], cam_vals, color="#4C72B0")
    ax1.set_title("Train images per camera")
    ax1.set_ylabel("# images")

    ax2.hist(imgs_per_id, bins=20, color="#55A868")
    ax2.set_title("Train: distribution of images per identity")
    ax2.set_xlabel("# images for one identity")
    ax2.set_ylabel("# identities")

    fig.suptitle("Phase 0 — dataset statistics (train split)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
