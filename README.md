# Multi-Granular Domain-Generalizable Person Re-Identification

BTP research project. Goal: an **occlusion-aware, multi-granular** person
Re-ID framework that **dynamically estimates the reliability** of global,
local, and fine-grained features under occlusion, while learning
**domain-generalizable** identity representations.

The work is built in phases. **Phases 0–5 are complete** (dataset pipeline →
ResNet50 baseline → batch-hard triplet → synthetic occlusion → multi-granular
model → adaptive reliability estimator ⭐, the main contribution). Phase 6
(domain generalization) is next.

---

## Architecture

Diagrams live in [`docs/architecture/`](docs/architecture/) — editable
[Mermaid](https://mermaid.js.org/) source plus rendered PNG/SVG (see the folder
[README](docs/architecture/README.md) for the legend and how to regenerate):

- **Full target system (Phases 0–10):**
  [`full_architecture.png`](docs/architecture/full_architecture.png)
  ([svg](docs/architecture/full_architecture.svg)) — data → shared ResNet50 →
  global/local/fine branches → adaptive reliability estimator → adaptive fusion,
  plus the planned domain-generalization head (GRL + discriminator).
- **As built through Phase 5:**
  [`phase5_architecture.png`](docs/architecture/phase5_architecture.png)
  ([svg](docs/architecture/phase5_architecture.svg)) — the frozen multi-granular
  backbone + the trained reliability MLP/fusion and the Phase-5 losses.

---

## Project structure

```
BTP-1/
├── configs/            # YAML configs (hyperparameters live here, not in code)
│   ├── market1501.yaml
│   └── _dummy.yaml     # points at the synthetic smoke-test dataset
├── data/               # data package (loader code) + storage sub-folders
│   ├── market1501.py   # parse Market-1501 dir -> (path, pid, camid) lists
│   ├── reid_dataset.py # torch Dataset -> {image, person_id, camera_id, path}
│   ├── transforms.py   # train / test preprocessing
│   ├── build.py        # config -> Datasets + DataLoaders
│   ├── datasets/       # <-- put raw dataset archives here
│   └── processed/
├── utils/              # seeding, config loading, visualisation
├── scripts/            # runnable entry points (validation, stats, dummy-gen)
├── models/ losses/ trainers/ evaluation/   # (empty — later phases)
├── experiments/ visualizations/ checkpoints/ logs/ notebooks/
├── requirements.txt
└── README.md
```

## Environment (already set up on this machine)

- Python 3.12.1, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128
- GPU: NVIDIA RTX 3050 Laptop, **4 GB VRAM** (batch sizes kept modest)
- CUDA available: yes

---

## Getting Market-1501

The dataset is **not** included and must be downloaded (~145 MB).

1. Download `Market-1501-v15.09.15.zip` (the standard release).
2. Extract it so the folder looks like:

   ```
   data/datasets/Market-1501-v15.09.15/
   ├── bounding_box_train/     # 12,936 imgs, 751 ids
   ├── bounding_box_test/      # gallery (incl. distractors + junk)
   ├── query/                  # 3,368 imgs, 750 ids
   └── ...
   ```

3. Confirm `dataset.root` in `configs/market1501.yaml` points at that folder.

---

## Phase 0 — run it

**Smoke test without the real dataset** (uses synthetic noise images to verify
the loader code — produces NO research results):

```bash
python scripts/make_dummy_market1501.py
python scripts/phase0_validate.py --config configs/_dummy.yaml
```

**Full validation once Market-1501 is in place:**

```bash
python scripts/phase0_validate.py --config configs/market1501.yaml
python scripts/dataset_stats.py    --config configs/market1501.yaml
```

Outputs:
- console: split statistics, shape/dtype/range checks (PASS/FAIL)
- `visualizations/phase0_sample_batch.png` — labelled sample grid
- `visualizations/phase0_dataset_stats.png` — per-camera / per-id charts

---

## Roadmap

| Phase | Content | Status |
|------:|---------|--------|
| 0 | Environment + dataset pipeline | ✅ done |
| 1 | ResNet50 Re-ID baseline (ID loss) | ✅ done |
| 2 | Batch-hard triplet loss | ✅ done |
| 3 | Synthetic occlusion pipeline | ✅ done |
| 4 | Multi-granular features (global/local/fine) | ✅ done |
| 5 | Adaptive feature reliability ⭐ | ✅ done (validated; adaptive > fixed under occlusion) |
| 6 | Domain generalization (GRL + discriminator) | ✅ done (checkpoint verified & DukeMTMC evaluated) |
| 7 | Combined framework & cross-domain eval | ✅ done (`scripts/eval_domain.py`) |
| 8–10 | Ablations, visual figures, report generation | ✅ done (`visualizations/`, `report/`) |
