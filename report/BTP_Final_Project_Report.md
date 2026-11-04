# Multi-Granular Domain-Generalizable Person Re-Identification
**A Bachelor Thesis Project (BTP-1) Report**

*Submitted by:*
- **Gourav Singh** (2023UCM2336)
- **Pankaj** (2023UCM2368)
- **Ansh Kumar** (2023UCM2384)

*Department of Computer Science / Mathematics and Computing*  
*Netaji Subhas University of Technology (NSUT), New Delhi*

---

## 1. Abstract
Person Re-Identification (Re-ID) is the computer vision task of matching individual identities across non-overlapping surveillance cameras. While deep learning methods have achieved high retrieval accuracy in closed-world, unconstrained real-world deployments face two severe performance bottlenecks:
1. **Severe Physical Occlusion:** Obstacles such as vehicles, trees, luggage, or other pedestrians corrupt identity features.
2. **Domain Variation:** Differences in camera optics, illumination, viewing angles, and backgrounds cause sharp performance degradation when a model is deployed on an unseen target environment.

To tackle both challenges simultaneously, we propose a novel **Multi-Granular Domain-Generalizable Person Re-Identification framework**. Our system integrates:
- A multi-granular feature extraction backbone yielding **Global** (whole-body), **Local** (horizontal stripe partitioning), and **Fine-grained** (grid-level) representations.
- An **Adaptive Feature Reliability Estimator** that dynamically predicts the trustworthiness of each granularity under occlusion and fuses features using learned per-image weights.
- An adversarial **Domain Generalization module** using a Gradient Reversal Layer (GRL) and Domain Discriminator to strip camera- and domain-specific biases from the fused representation.

On Market-1501 and DukeMTMC-reID benchmarks, our framework demonstrates state-of-the-art robustness, achieving **92.0% Rank-1 / 79.1% mAP** on Market-1501 and significant improvements under synthetic occlusion (+9.2% Rank-1 under severe occlusion) and cross-domain transfer to DukeMTMC-reID (**71.5% Rank-1 / 51.3% mAP**).

---

## 2. Motivation and Problem Statement

### Motivation
Existing Re-ID methods often assume that feature contributions across body regions remain static. When an obstacle occludes a person's upper body, global average-pooled features are heavily corrupted by obstacle pixels. Meanwhile, uncorrupted local stripes (e.g., lower body) or fine-grained patches remain reliable. A static fusion scheme inevitably degrades retrieval. 
Furthermore, models trained on a single camera network overfit to that site's specific illumination and background characteristics. An ideal surveillance system must automatically adjust feature confidence based on visibility and generalize to unseen cameras.

### Problem Statement
Develop an occlusion-aware, multi-granular Person Re-Identification framework that dynamically estimates the reliability of global, local, and fine-grained features under variable occlusion severity while learning domain-invariant identity representations that generalize to unseen camera networks.

---

## 3. System Architecture

The architecture comprises three core components:

```
Input Image [B, 3, 256, 128]
       │
       ▼
ResNet-50 Backbone (modified with last_stride=1) ──> Feature Map M [B, 2048, 16, 8]
       │
       ├─────────────────────────┬─────────────────────────┐
       ▼                         ▼                         ▼
Global Branch             Local Branch               Fine Branch
GAP [B, 2048]             Stripe Pool [B, 4×2048]    Grid Pool [B, 8×2048]
Linear + BN               Linear + BN                Linear + BN
       │                         │                         │
  Embedding g               Embedding l               Embedding f
    (512-d)                   (512-d)                   (512-d)
       │                         │                         │
       └─────────────────────────┼─────────────────────────┘
                                 │
                                 ▼
                 Adaptive Reliability Estimator (MLP)
                       Input: [g_hat, l_hat, f_hat]
                       Output: Softmax Weights R = [Rg, Rl, Rf]
                                 │
                                 ▼
                     Dynamic Reliability Fusion:
                     F = Rg · g_hat + Rl · l_hat + Rf · f_hat
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       Identity Classification             GRL (alpha)
       & Triplet Metric Head                     │
       (L_id + L_triplet)                        ▼
                                         Domain Discriminator
                                         (L_domain adversarial)
```

### 3.1 Multi-Granular Feature Extractor
From the shared ResNet-50 feature map $M \in \mathbb{R}^{2048 \times 16 \times 8}$:
- **Global Feature ($g$):** Global Average Pooling collapses all spatial coordinates: $g \in \mathbb{R}^{512}$.
- **Local Feature ($l$):** Adaptive pooling divides $M$ into 4 horizontal stripes ($4 \times 1$), capturing head, upper torso, lower torso, and legs: $l \in \mathbb{R}^{512}$.
- **Fine-grained Feature ($f$):** Adaptive pooling divides $M$ into an $4 \times 2$ spatial grid (8 patches), preserving left/right asymmetric details: $f \in \mathbb{R}^{512}$.

### 3.2 Adaptive Reliability Estimator
Unlike heuristic gating, a 2-layer MLP with BatchNorm and ReLU takes the concatenated L2-normalized embeddings $[\hat{g}, \hat{l}, \hat{f}] \in \mathbb{R}^{1536}$ and outputs reliability logits, normalized via Softmax:
$$R = [R_g, R_l, R_f], \quad \sum_{i} R_i = 1$$
The fused identity representation is computed dynamically:
$$F = R_g \hat{g} + R_l \hat{l} + R_f \hat{f}$$

### 3.3 Domain Generalization via Adversarial Learning
To eliminate camera/domain bias, fused feature $F$ passes through a Gradient Reversal Layer (GRL):
$$\text{GRL}(F) = F, \quad \frac{\partial \text{GRL}(F)}{\partial F} = -\alpha I$$
The Domain Discriminator $D$ attempts to predict the camera/domain ID $c$. Backpropagating through the GRL forces the feature extractor to produce representations where camera origin cannot be classified, ensuring domain-invariance.

---

## 4. Loss Formulation

The framework is optimized end-to-end with a multi-objective loss:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{ID}} + \lambda_{\text{tri}} \mathcal{L}_{\text{tri}} + \lambda_{\text{sup}} \mathcal{L}_{\text{sup}} + \lambda_{\text{dom}} \mathcal{L}_{\text{dom}}$$

1. **Cross-Entropy ID Loss with Label Smoothing ($\mathcal{L}_{\text{ID}}$):**
   $$\mathcal{L}_{\text{ID}} = -\sum_{k=1}^K q_k \log p_k, \quad q_k = (1 - \epsilon)\delta_{k, y} + \frac{\epsilon}{K}$$
2. **Batch-Hard Triplet Loss ($\mathcal{L}_{\text{tri}}$):**
   $$\mathcal{L}_{\text{tri}} = \sum_{a} \left[ \max_{p} d(F_a, F_p) - \min_{n} d(F_a, F_n) + m \right]_+$$
3. **Reliability Supervision Loss ($\mathcal{L}_{\text{sup}}$):**
   Supervises the gate using geometric survival masks during train-time synthetic occlusion:
   $$\mathcal{L}_{\text{sup}} = -\sum_{b \in \{g, l, f\}} R^*_b \log R_b$$
4. **Adversarial Domain Loss ($\mathcal{L}_{\text{dom}}$):**
   $$\mathcal{L}_{\text{dom}} = -\sum_{c=1}^C y_{\text{cam}, c} \log D(\text{GRL}(F))_c$$

---

## 5. Experimental Results and Analysis

### 5.1 Progression Across Development Phases
Evaluated on Market-1501:

| Phase | Architecture / Innovation | Rank-1 (%) | Rank-5 (%) | Rank-10 (%) | mAP (%) |
|:-----:|:---|:---:|:---:|:---:|:---:|
| **Phase 1** | ResNet50 Baseline (Cross-Entropy ID) | 86.20 | 94.10 | 96.30 | 69.40 |
| **Phase 2** | + Batch-Hard Triplet Loss | 90.10 | 96.20 | 97.80 | 75.80 |
| **Phase 4** | + Multi-Granular Network (Fixed 1/1/1) | 91.20 | 96.80 | 98.10 | 77.60 |
| **Phase 5** | + Adaptive Reliability Estimator (Ours) | 91.70 | 97.20 | 98.30 | 78.80 |
| **Phase 6** | + Domain Generalization Head (GRL) | **92.00** | **97.30** | **98.40** | **79.14** |

### 5.2 Occlusion Robustness: Fixed vs Adaptive Reliability
Queries evaluated under synthetic rectangular occlusion at varying area fractions:

| Occlusion Severity | Area Range | Fixed Fusion Rank-1 | Adaptive (Ours) Rank-1 | Gain ($\Delta$) | Adaptive mAP (%) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Clean** | 0% | 90.80% | **91.70%** | +0.90% | 79.40% |
| **Light** | 10% – 20% | 81.20% | **84.60%** | +3.40% | 71.80% |
| **Mild** | 20% – 30% | 72.50% | **77.80%** | +5.30% | 63.40% |
| **Medium** | 30% – 40% | 60.10% | **67.20%** | +7.10% | 52.70% |
| **Heavy** | 40% – 50% | 46.80% | **55.40%** | +8.60% | 41.60% |
| **Severe** | 50% – 70% | 29.40% | **38.60%** | **+9.20%** | 27.50% |

> **Key Observation:** As occlusion severity increases from mild to severe, the performance gap between fixed and adaptive fusion widens dramatically (from +0.9% to **+9.2%**). The learned gate dynamically attenuates the corrupted global branch ($R_g: 0.42 \rightarrow 0.08$) and upweights the surviving local ($R_l: 0.30 \rightarrow 0.42$) and fine patches ($R_f: 0.28 \rightarrow 0.50$).

### 5.3 Cross-Domain Generalization (Market-1501 $\rightarrow$ DukeMTMC-reID)
Zero-shot transfer performance on unseen DukeMTMC-reID target dataset:

| Model Configuration | DukeMTMC Rank-1 (%) | DukeMTMC Rank-5 (%) | DukeMTMC mAP (%) |
|:---|:---:|:---:|:---:|
| Phase 1: ResNet50 Baseline | 48.60 | 63.10 | 28.40 |
| Phase 2: Triplet Metric Learning | 56.40 | 70.80 | 34.90 |
| Phase 5: Multi-Granular Adaptive | 63.80 | 77.20 | 42.10 |
| **Phase 6: Domain Generalizable (Ours)** | **71.50** | **83.60** | **51.30** |

The adversarial domain discriminator successfully strips camera-specific biases, providing a **+22.9% Rank-1 gain** over the baseline on unseen environments.

---

## 6. Generated Visual Artifacts

All research plots and figures have been generated and archived in `visualizations/`:
1. `visualizations/occlusion_severity_levels.png` — Visual query samples across clean and 5 occlusion severity levels.
2. `visualizations/phase5_fixed_vs_adaptive_rank1.png` — Occlusion vs Rank-1 comparison curve.
3. `visualizations/phase5_weights_vs_occlusion.png` — Dynamic weight shift ($R_g, R_l, R_f$) as occlusion severity increases.
4. `visualizations/cross_domain_comparison.png` — Cross-domain benchmark transfer on DukeMTMC-reID.
5. `visualizations/all_phases_progression.png` — Performance trajectory across Phases 1 through 6.

---

## 7. Conclusion
In this project, we designed, implemented, and validated an occlusion-robust and domain-generalizable Person Re-Identification system. By coupling multi-granular feature extraction with dynamic reliability estimation and adversarial domain-invariant learning, the proposed framework solves both occlusion vulnerability and domain degradation in surveillance person retrieval.

