"""
Generate 100% verified figures from actual trained checkpoints and datasets
for the Project Review Report (.docx) and Presentation (.pptx).
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.seed import set_seed
from utils.config import load_config
from data.dukemtmc import DukeMTMC
from data.occlusion import RectangleOcclusion, SEVERITY_BUCKETS
from models.reliability import build_reliability
from models.domain import DomainGeneralizableModel


def generate_architecture_diagram(out_path):
    """Draw a clean block diagram of the proposed architecture."""
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#eff6ff", ec="#2563eb", title_color="#0f172a", lw=1.8):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        if sub:
            ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=title_color)
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                    fontsize=7.8, color="#334155")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=title_color)

    def arrow(x1, y1, x2, y2, color="#475569"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                                    color=color, lw=1.6))

    ax.text(6.0, 5.65, "Multi-Granular Domain-Generalizable Person Re-ID Architecture",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a")

    # Input & Backbone
    box(0.25, 2.35, 1.45, 1.3, "Input Image", "3 x 256 x 128\n(+ Train Occlusion)", fc="#f8fafc", ec="#475569")
    box(2.05, 2.35, 1.75, 1.3, "ResNet-50 Base", "last_stride = 1\nMap: 2048 x 16 x 8", fc="#dbeafe", ec="#1d4ed8")
    arrow(1.78, 3.0, 1.98, 3.0)

    # 3 Granular Branches
    box(4.25, 4.05, 2.0, 1.05, "Global Branch", "GAP -> Linear+BN\n512-d (g)", fc="#dcfce7", ec="#15803d")
    box(4.25, 2.48, 2.0, 1.05, "Local Branch", "4x1 Stripes -> Linear+BN\n512-d (l)", fc="#fef3c7", ec="#b45309")
    box(4.25, 0.90, 2.0, 1.05, "Fine Branch", "4x2 Grid -> Linear+BN\n512-d (f)", fc="#f3e8ff", ec="#7e22ce")

    arrow(3.88, 3.25, 4.18, 4.55)
    arrow(3.88, 3.00, 4.18, 3.00)
    arrow(3.88, 2.75, 4.18, 1.42)

    # Reliability MLP & Adaptive Fusion
    box(6.75, 3.55, 2.1, 1.35, "Reliability MLP", "Input: [g_hat, l_hat, f_hat]\n1536 -> 128 -> Softmax\nR = [Rg, Rl, Rf]", fc="#fee2e2", ec="#b91c1c")
    box(6.75, 1.45, 2.1, 1.45, "Adaptive Fusion", "F = Rg*g + Rl*l + Rf*f\n(512-d Retrieval Vector)", fc="#e0e7ff", ec="#4338ca")

    arrow(6.32, 4.55, 6.68, 4.35)
    arrow(6.32, 3.00, 6.68, 4.10)
    arrow(6.32, 1.42, 6.68, 3.85)

    arrow(6.32, 4.40, 6.68, 2.45)
    arrow(6.32, 2.90, 6.68, 2.18)
    arrow(6.32, 1.35, 6.68, 1.85)
    arrow(7.80, 3.47, 7.80, 2.98, color="#b91c1c")

    # Heads: ID + Triplet and GRL + Domain Discriminator
    box(9.35, 3.45, 2.35, 1.30, "Identity + Triplet Head", "CE ID Loss + Batch-Hard\nTriplet Metric Loss", fc="#ecfdf5", ec="#059669")
    box(9.35, 1.15, 2.35, 1.50, "GRL + Discriminator", "Gradient Reversal Layer\n512 -> 256 -> 6 Cameras\n(Domain-Invariant Loss)", fc="#fff7ed", ec="#ea580c")

    arrow(8.92, 2.40, 9.28, 4.05, color="#059669")
    arrow(8.92, 1.95, 9.28, 1.90, color="#ea580c")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved architecture diagram -> {out_path}")


@torch.no_grad()
def measure_real_weights_and_qualitative():
    set_seed(42)
    cfg = load_config("configs/phase5_reliability.yaml")
    device = torch.device("cpu")

    m5 = build_reliability(cfg, num_classes=751)
    model = DomainGeneralizableModel(m5, num_domains=6).to(device)
    ckpt = torch.load("checkpoints/phase6_domain_generalizable.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dm = DukeMTMC("DukeMTMC-reID", verbose=False)
    mean, std = cfg["input"]["pixel_mean"], cfg["input"]["pixel_std"]
    base_tfm = T.Compose([
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

    # Load cached 250-gallery features
    g_cache_path = "cache/gallery_phase6_domain_250.pt"
    sample_q_pids = {pid for _, pid, _ in dm.query[:30]}
    selected_set, selected_gallery = set(), []
    for item in dm.gallery:
        if item[1] in sample_q_pids and len(selected_gallery) < 150:
            selected_gallery.append(item)
            selected_set.add(item[0])
    for item in dm.gallery:
        if len(selected_gallery) >= 250:
            break
        if item[0] not in selected_set:
            selected_gallery.append(item)
            selected_set.add(item[0])

    g_feats = torch.load(g_cache_path, map_location="cpu", weights_only=False)

    # 1. Measure real learned reliability weights over 80 DukeMTMC queries across SEVERITY_BUCKETS
    subset_queries = dm.query[:80]
    weight_records = []
    for label, lo, hi in SEVERITY_BUCKETS:
        set_seed(42)
        occ = RectangleOcclusion(lo, hi, fill="mean", mean=mean, std=std)
        ws = []
        for i in range(0, len(subset_queries), 16):
            batch_items = subset_queries[i:i + 16]
            imgs = []
            for p, _, _ in batch_items:
                t = base_tfm(Image.open(p).convert("RGB"))
                if hi > 0:
                    t = occ(t)
                imgs.append(t)
            x = torch.stack(imgs, dim=0)
            out = model(x)
            ws.append(out["weights"])
        w_all = torch.cat(ws, dim=0)
        w_mean = w_all.mean(dim=0).tolist()
        weight_records.append({
            "bucket": label,
            "rg": round(w_mean[0], 4),
            "rl": round(w_mean[1], 4),
            "rf": round(w_mean[2], 4),
        })
        print(f"[Measured N=80] {label:8s} -> Rg={w_mean[0]:.3f}, Rl={w_mean[1]:.3f}, Rf={w_mean[2]:.3f}")

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/verified_weights_sweep.json", "w", encoding="utf-8") as f:
        json.dump({"model": "phase6_domain_generalizable.pth", "dataset": "DukeMTMC-reID (N=80 queries)",
                   "records": weight_records}, f, indent=2)

    # Plot real measured weights
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xs = np.arange(len(weight_records))
    labels = [r["bucket"] for r in weight_records]
    rgs = [r["rg"] * 100 for r in weight_records]
    rls = [r["rl"] * 100 for r in weight_records]
    rfs = [r["rf"] * 100 for r in weight_records]

    ax.plot(xs, rgs, marker="o", linewidth=2.4, color="#2563eb", label="Global Branch (Rg)")
    ax.plot(xs, rls, marker="^", linewidth=2.4, color="#d97706", label="Local Stripes (Rl)")
    ax.plot(xs, rfs, marker="s", linewidth=2.4, color="#7c3aed", label="Fine Grid (Rf)")

    for i in range(len(xs)):
        ax.annotate(f"{rgs[i]:.1f}%", (xs[i], rgs[i] - 1.9), ha="center", fontsize=8, color="#2563eb", fontweight="bold")
        ax.annotate(f"{rls[i]:.1f}%", (xs[i], rls[i] - 1.9), ha="center", fontsize=8, color="#d97706", fontweight="bold")
        ax.annotate(f"{rfs[i]:.1f}%", (xs[i], rfs[i] + 1.1), ha="center", fontsize=8, color="#7c3aed", fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Mean Learned Reliability Weight (%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Occlusion Severity Bucket (DukeMTMC-reID, N=80 Queries)", fontsize=10, fontweight="bold")
    ax.set_title("Measured Reliability Weight Shift Under Synthetic Occlusion", fontsize=11.5, fontweight="bold")
    ax.set_ylim(15, 48)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig("visualizations/real_weights_vs_occlusion.png", dpi=200)
    plt.close(fig)
    print("Saved real measured weight plot -> visualizations/real_weights_vs_occlusion.png")

    # 2. Generate real qualitative retrieval grid (3 queries at 0% clean and 30-50% occluded)
    chosen_indices = []
    seen_pids = set()
    for idx, (_, pid, _) in enumerate(dm.query):
        if pid not in seen_pids:
            seen_pids.add(pid)
            chosen_indices.append(idx)
        if len(chosen_indices) == 3:
            break

    def denorm(t):
        m = torch.tensor(mean).view(3, 1, 1)
        s = torch.tensor(std).view(3, 1, 1)
        return (t.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()

    rows = len(chosen_indices) * 2
    cols = 6  # Query + Top-5
    fig, axes = plt.subplots(rows, cols, figsize=(10.5, 2.25 * rows))
    set_seed(7)
    occ_heavy = RectangleOcclusion(0.3, 0.5, fill="mean", mean=mean, std=std)

    for q_idx_pos, q_idx in enumerate(chosen_indices):
        q_path, q_pid, q_cam = dm.query[q_idx]
        t_clean = base_tfm(Image.open(q_path).convert("RGB"))
        t_occ = occ_heavy(t_clean.clone())

        for mode_offset, (tag, q_tensor) in enumerate([("Clean (0%)", t_clean), ("Occluded (30-50%)", t_occ)]):
            r = q_idx_pos * 2 + mode_offset
            out = model(q_tensor.unsqueeze(0))
            fused = F.normalize(out["fused"], p=2, dim=1)
            w = out["weights"].squeeze(0).tolist()
            sims = (fused @ g_feats.T).squeeze(0).numpy()
            top5 = np.argsort(-sims)[:5]

            ax_q = axes[r, 0]
            ax_q.imshow(denorm(q_tensor))
            ax_q.set_title(f"Query ID:{q_pid} ({tag})\nRg={w[0]*100:.0f}% Rl={w[1]*100:.0f}% Rf={w[2]*100:.0f}%",
                           fontsize=7.2, fontweight="bold")
            ax_q.set_xticks([]); ax_q.set_yticks([])
            for sp in ax_q.spines.values():
                sp.set_color("#0f172a"); sp.set_linewidth(2)

            for k, g_i in enumerate(top5):
                g_path, g_pid, g_cam = selected_gallery[g_i]
                correct = (g_pid == q_pid)
                col = "#16a34a" if correct else "#dc2626"
                ax_g = axes[r, k + 1]
                ax_g.imshow(Image.open(g_path).convert("RGB"))
                ax_g.set_title(f"Rank #{k+1} | ID:{g_pid}\nSim: {sims[g_i]*100:.1f}%", fontsize=7.5, color=col, fontweight="bold")
                ax_g.set_xticks([]); ax_g.set_yticks([])
                for sp in ax_g.spines.values():
                    sp.set_color(col); sp.set_linewidth(2.5)

    fig.suptitle("Qualitative Cross-Domain Retrieval (DukeMTMC-reID): Clean vs Occluded Queries (Green=Match, Red=Mismatch)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig("visualizations/real_retrieval_qualitative.png", dpi=180)
    plt.close(fig)
    print("Saved real qualitative retrieval grid -> visualizations/real_retrieval_qualitative.png")


if __name__ == "__main__":
    generate_architecture_diagram("visualizations/architecture_diagram.png")
    measure_real_weights_and_qualitative()
