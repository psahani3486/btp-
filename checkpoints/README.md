# Model Checkpoints

Trained PyTorch checkpoints (`.pth`) across all project phases:

- `phase1_baseline.pth` — Phase 1: ResNet-50 Baseline (Cross-Entropy)
- `phase2_triplet.pth` — Phase 2: ResNet-50 + Batch-Hard Triplet Loss
- `phase4_mgn.pth` — Phase 4: Multi-Granular Network (Global / Local / Fine)
- `phase5_reliability_sup.pth` — Phase 5: Adaptive Reliability Estimator (Supervised)
- `phase6_domain_generalizable.pth` — Phase 6: Frozen Backbone + GRL Domain Discriminator
- `phase7_ibn_unfrozen_dg.pth` — Phase 7: ResNet-50-IBN-a + Unfrozen GRL
- `phase7b_ibn_scaled_dg.pth` — Phase 7B: ResNet-50-IBN-a + Scaled Logits + ColorJitter
- `phase8_option2_mixstyle_gem.pth` — Phase 8: IBN-a + MixStyle + GeM + 384x128 + CosFace

*(Note: `.pth` weight files are excluded from Git via `.gitignore` because they exceed GitHub's 100 MB single-file limit.)*
