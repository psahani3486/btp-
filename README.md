# Multi-Granular Domain-Generalizable Person Re-Identification

An **occlusion-aware, multi-granular, domain-generalizable** Person Re-Identification (Re-ID) framework trained on **Market-1501** and evaluated zero-shot on **DukeMTMC-reID**.

The framework extracts features at three spatial granularities (**global** silhouette, **local** horizontal stripes, and **fine** grid patches), dynamically estimates per-branch **reliability weights** under occlusion, and enforces **domain invariance** via ResNet-50-IBN-a, MixStyle, GeM pooling, CosFace margin, and Gradient Reversal (GRL).

---

## System Architecture

```mermaid
flowchart LR
    X["Input Image (256x128 or 384x128)"] --> B["Backbone: ResNet-50 / IBN-a (+ MixStyle)"]
    B --> G["Global Pool (1x1) -> 512-d"]
    B --> L["Local Stripes (4x1) -> 512-d"]
    B --> F["Fine Grid (4x2) -> 512-d"]
    G --> R["Reliability MLP (1536 -> 128 -> 3 softmax)"]
    L --> R
    F --> R
    R -->|"w_g, w_l, w_f"| U["Adaptive Weighted Fusion (512-d)"]
    U --> ID["ID Classifier / CosFace + Triplet Loss"]
    U -->|"Gradient Reversal (GRL)"| D["Camera Domain Discriminator (6 cams)"]
```

Pre-generated architecture and evaluation plots are stored in [`visualizations/`](visualizations/):
- [`visualizations/full_system_architecture_phase8.png`](visualizations/full_system_architecture_phase8.png) — End-to-end Phase 8 architecture
- [`visualizations/all_phases_progression.png`](visualizations/all_phases_progression.png) — Progression across Phases 1–8
- [`visualizations/phase5_weights_vs_occlusion.png`](visualizations/phase5_weights_vs_occlusion.png) — Adaptive reliability weight shifts under occlusion

---

## Project Structure

```text
.
├── app/                   # OmniSight FastAPI backend & interactive web demo UI
│   ├── engine.py          # Checkpoint loader, DukeMTMC gallery cache, occluded search
│   ├── main.py            # FastAPI endpoints (/api/samples, /api/search, /api/stats)
│   └── static/index.html  # Frontend UI
├── configs/               # YAML configs for every phase (_dummy.yaml .. phase8)
├── data/                  # Dataset parsers (Market-1501, DukeMTMC), PK sampler, occlusion
│   ├── market1501.py      # Market-1501 directory parser
│   ├── dukemtmc.py        # DukeMTMC-reID directory parser
│   ├── reid_dataset.py    # PyTorch Dataset wrapper
│   ├── transforms.py      # Train/test preprocessing pipelines
│   ├── occlusion.py       # Synthetic rectangular occlusion transform
│   ├── occlusion_supervision.py # Analytical branch survival targets for reliability MLP
│   ├── sampler.py         # RandomIdentitySampler (PK sampling)
│   └── build.py           # Config -> Datasets & DataLoaders
├── models/                # Backbone, MGN, Adaptive Reliability, IBN-a, MixStyle, GRL
│   ├── __init__.py        # build_model(cfg, num_classes) factory
│   ├── backbone.py        # ResNet-50 baseline + BNNeck
│   ├── ibn_resnet.py      # ResNet-50-IBN-a (Instance + Batch Normalization)
│   ├── mixstyle.py        # MixStyle feature-statistic mixing
│   ├── mgn.py             # MultiGranularNet (Global / Local / Fine + AdaptiveGeM2d)
│   ├── reliability.py     # ReliabilityMGN (adaptive MLP fusion + CosFace head)
│   └── domain.py          # DomainGeneralizableModel (GRL + DomainDiscriminator)
├── losses/                # Label-smoothed Cross-Entropy & Batch-Hard Triplet Loss
├── trainers/              # AMP training loops & WarmupMultiStepLR / differential optimizers
├── evaluation/            # CMC/mAP metrics, MGN/reliability eval, Flip-TTA, k-reciprocal rerank, alpha-QE
├── scripts/               # Runnable training, evaluation, ablation, and verification scripts
├── utils/                 # Config loader, seeding, ExperimentLogger, meters, plots
├── checkpoints/           # Saved model weights (.pth)
├── experiments/           # Logged JSON evaluation & ablation results
├── visualizations/        # Architecture diagrams, ablation plots, qualitative retrieval grids
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Phase Progression & Cross-Domain Benchmarks (Market-1501 → DukeMTMC-reID)

Zero-shot evaluation on **DukeMTMC-reID** (2,228 queries / 17,661 gallery images) without target-domain fine-tuning (sourced from [`experiments/full_dukemtmc_ablation.json`](experiments/full_dukemtmc_ablation.json), [`experiments/phase7b_dukemtmc_rerank.json`](experiments/phase7b_dukemtmc_rerank.json), [`experiments/phase8_dukemtmc_rerank.json`](experiments/phase8_dukemtmc_rerank.json), and [`experiments/phase8_ensemble_dukemtmc.json`](experiments/phase8_ensemble_dukemtmc.json)):

| Phase | Key Addition | Standard R1 | Standard mAP | + TTA / Re-Rank R1 | + Re-Rank / QE mAP |
|------:|--------------|------------:|-------------:|-------------------:|-------------------:|
| 1 | ResNet-50 Baseline (CE) | 20.69% | 11.15% | — | — |
| 2 | + Batch-Hard Triplet Loss | 25.58% | 13.51% | — | — |
| 4C | Multi-Granular Net (Fixed 1/1/1) | 31.37% | 16.92% | — | — |
| 5 | + Adaptive Reliability MLP ⭐ | 31.73% | 17.17% | — | — |
| 6 | + Domain Generalization (Frozen GRL) | 32.00% | 17.32% | 39.32% | 29.31% |
| 7 | + ResNet-50-IBN-a & Unfrozen GRL | 38.24% | 22.85% | 43.40% | 33.75% |
| 7B | + Scaled Logits & ColorJitter | 43.85% | 24.88% | 53.86% | 42.37% |
| 8 | + MixStyle + GeM + 384x128 + CosFace | 47.44% | 25.89% | 57.23% | 46.90% |
| **7B+8** | **Multi-Scale Ensemble (0.40 / 0.60)** | **51.75%** | **31.14%** | **59.83%** | **49.99%** |

---

## Quick Start & Verification Commands

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Validate Dataset & Pipeline (Phase 0)
```bash
# Fast synthetic smoke test (no dataset required after running make_dummy_market1501.py)
python scripts/make_dummy_market1501.py
python scripts/phase0_validate.py --config configs/_dummy.yaml

# Full Market-1501 dataset validation
python scripts/phase0_validate.py --config configs/market1501.yaml
```

### 3. Training Entry Points
```bash
python scripts/train_phase1.py      --config configs/phase1_baseline.yaml
python scripts/train_phase1.py      --config configs/phase2_triplet.yaml
python scripts/train_mgn.py         --config configs/phase4_mgn.yaml
python scripts/train_reliability.py --config configs/phase5_reliability.yaml
python scripts/train_phase7_dg.py   --config configs/phase8_option2_mixstyle_gem.yaml
```

### 4. Evaluation & Ablation Scripts
```bash
python scripts/eval_occlusion.py    --config configs/phase2_triplet.yaml --checkpoint checkpoints/phase2_triplet.pth
python scripts/eval_mgn.py          --config configs/phase4_mgn.yaml --checkpoint checkpoints/phase4_mgn.pth
python scripts/eval_reliability.py  --config configs/phase5_reliability.yaml --checkpoint checkpoints/phase5_reliability_sup.pth
python scripts/eval_domain.py       --duke_root DukeMTMC-reID
python scripts/eval_rerank.py       --config configs/phase8_option2_mixstyle_gem.yaml --checkpoint checkpoints/phase8_option2_mixstyle_gem.pth
```

### 5. Launch the Interactive Web Demo
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser, or run the API verification suite in another terminal:
```bash
python scripts/test_end_to_end.py
```
