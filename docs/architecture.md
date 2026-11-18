# System Architecture & Mathematical Specification

## 1. Architectural Overview

**Project Title:** *Deep Learning Based Decision Support System for Skin Cancer Diagnosis*  
**Foundational Segmentation Base Paper:** Muhammad Ahtsam Naeem, Shangming Yang, Muhammad Asim Saleem, Ashir Javeed, Tanveer Ahmad, *"A hybrid approach for accurate skin lesion segmentation using LEDNet and Swin-UMamba"*, **Scientific Reports**, 2026, DOI: `10.1038/s41598-026-38056-y`.

> **Scientific Integrity Note:** The base paper's published segmentation benchmarks (ISIC-2017 DSC: `0.9734`, ISIC-2018 DSC: `0.9753`, PH2 DSC: `0.9801`) are the published results of Naeem et al. (2026) and are never presented as measurements produced by our repository. Our work adapts the edge-guided Mamba segmentation paradigm and extends it into an end-to-end **6-stage segmentation-guided, multimodal, uncertainty-calibrated, and explainable decision-support pipeline** evaluated on HAM10000.

### Sequential Pipeline

```text
DERMOSCOPIC / CLINICAL IMAGE (I)
  │
  ▼  [Stage 1: Edge-Guided Lesion Segmentation]
Hybrid LEDNet + Swin-UMamba (DAM + ConvLSTM + SS2D Mamba Bottleneck + EGM)
  │  Outputs: Mask (M), Boundary Map (E), Change Map (C), Confidence Map
  ▼  [Stage 2: Mask-Conditioned ROI Isolation]
I_lesion = I ⊙ M  ──►  Config A (Raw) | Config B (Masked Full) | Config C (Cropped ROI)
  │
  ├──► Stream A (Local Morphology): ConvNeXt-Tiny/Base ──► F_local (Pigment network, globules, scale)
  ├──► Stream B (Global Context):   Swin-Tiny/Base     ──► F_global (Asymmetry, structural context)
  └──► Stream C (Clinical Metadata): MetadataMLP       ──► F_meta (Age, Sex, Localization + Missingness)
  │
  ▼  [Stage 4: Cross-Attention Visual-Clinical Fusion]
CrossAttn(Q = F_global, K = F_local, V = F_local) = Softmax(Q K^T / sqrt(D)) V  ⊕  F_meta
  │
  ▼  [Stage 5: Classification, Calibration & Uncertainty]
Cost-Sensitive / Focal Loss Classifier ──► Validation Temperature Scaling (T)
  ├──► Differential Output: TOP-1 Primary Candidate & TOP-3 Candidates
  ├──► Uncertainty Telemetry: P_top1, Margin_12 = P_top1 - P_top2, Entropy H(p), MC Variance, ECE
  └──► Review Flag: "High Diagnostic Uncertainty — Specialist Review Recommended"
  │
  ▼  [Stage 6: Explainable AI (XAI) & Validation]
Grad-CAM & Score-CAM + Inside-vs-Outside Lesion Attribution Mass Ratio + Descriptive ABCDE Cues
```

---

## 2. Stage-by-Stage Mathematical Formulation

### Stage 1: Hybrid LEDNet + Swin-UMamba Segmentation (`src/segmentation/`)
- **Difference Analysis Module (`src/segmentation/dam.py`):** Computes multi-scale foreground-vs-context feature differences $\Delta F_l = |F_{\text{local}}^{(l)} - \mathcal{P}_{\text{ctx}}(F^{(l)})|$, applies dynamic channel-spatial weighting, and refines features coarse-to-fine via a 2D ConvLSTM cell:
  $$(h_l, c_l) = \text{ConvLSTM2D}(W_{\text{dyn}} \odot F_{\text{local}}^{(l)} + (1 - W_{\text{dyn}}) \odot \Delta F_l, \; (h_{l+1}^{\uparrow}, c_{l+1}^{\uparrow}))$$
- **Bidirectional Selective State Space Bottleneck (`src/segmentation/mamba_fallback.py`, `swin_umamba.py`):** Models long-range spatial dependencies at linear complexity $\mathcal{O}(N)$ over flattened spatial tokens $N = H_b \times W_b$.
  - *Documented Adaptation (Section 25 & 34):* Because native `mamba-ssm` / `causal-conv1d` CUDA extensions lack prebuilt wheels on Windows 11 + CUDA 12.1, `BidirectionalMambaBlock` provides an explicit hardware-compatible PyTorch Selective State Space fallback (`USING_NATIVE_MAMBA = False`) that preserves exact tensor signatures and bidirectional recurrent gating.
- **Edge Guidance Module (`src/segmentation/egm.py`):** Combines shallow high-resolution features and deep semantic features to predict boundary logits $\hat{E}$ and transition change logits $\hat{C}$, supervised by:
  $$\mathcal{L}_{\text{EGM}} = \alpha \, \mathcal{L}_{\text{edge}}(\hat{E}, E_{\text{gt}}) + \beta \, \mathcal{L}_{\text{change}}(\hat{C}, M_{\text{gt}})$$

### Stage 2: Mask-Conditioned ROI Isolation (`src/segmentation/roi.py`)
Given input image $I \in \mathbb{R}^{H \times W \times 3}$ and predicted mask $M \in [0, 1]^{H \times W}$:
$$I_{\text{lesion}} = I \odot M_{\text{soft}}$$
Supports three experimental configurations:
- **Configuration A (`raw`):** Unmodified dermoscopic image $I$.
- **Configuration B (`masked_full`):** Full image with non-lesion background attenuated ($I_{\text{lesion}}$).
- **Configuration C (`crop`):** Tightly cropped lesion bounding box with $18\%\text{–}25\%$ perilesional context padding and empty/invalid mask fallback protection.

### Stage 3 & 4: Dual-Domain Feature Extraction & Cross-Attention Fusion (`src/backbones/`, `src/fusion/`)
- **Stream A (Local):** ConvNeXt-Tiny (`768`-dim) captures fine-grained local textures, hyperkeratotic scale, and pigment network structures.
- **Stream B (Global):** Swin-Tiny (`768`-dim) models global lesion symmetry and border structure via shifted-window self-attention.
- **Stream C (Authentic Clinical Metadata):** Encodes `age` (normalized), `sex` (one-hot including `unknown` missingness indicator), and `localization` (14 anatomical categories including `unknown`) into a `32`-dim embedding via `MetadataMLP`.
- **Cross-Attention Fusion (`src/fusion/cross_attention.py`):**
  $$Q = F_{\text{Swin}} W_Q, \quad K = F_{\text{ConvNeXt}} W_K, \quad V = F_{\text{ConvNeXt}} W_V$$
  $$\text{CrossAttn}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{D}}\right) V$$

### Stage 5: Classification, Calibration & Uncertainty (`src/classification/`, `src/uncertainty/`)
- **Imbalance-Aware Losses:** Supports Class-Weighted Focal Loss and Clinical Cost-Sensitive Loss (`src/classification/losses.py`) with weights computed strictly on the training fold.
- **Post-Hoc Temperature Scaling (`src/classification/calibration.py`):** Learns scalar temperature $T > 0$ on validation logits:
  $$\hat{p}_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
- **Separate Uncertainty Indicators (`src/uncertainty/selective_prediction.py`):**
  - Maximum predicted probability: $P_{\text{top1}} = \max_c \hat{p}_c$
  - Top-1 vs Top-2 margin: $\text{Margin}_{12} = P_{\text{top1}} - P_{\text{top2}}$
  - Predictive entropy: $H(\hat{p}) = -\sum_{c=1}^{7} \hat{p}_c \log(\hat{p}_c)$
  - Epistemic variance via $T=10$ Monte Carlo Dropout passes (`src/uncertainty/mc_dropout.py`).

### Stage 6: Explainable AI & Quantitative Attribution Validation (`src/xai/`)
- **Grad-CAM (`src/xai/gradcam.py`) & Score-CAM (`src/xai/score_cam.py`):** Generates spatial attribution heatmaps from the final ConvNeXt spatial stage.
- **Inside-vs-Outside Lesion Attribution Validation (`src/xai/evaluation.py`):**
  $$\text{Inside Attribution Ratio} = \frac{\sum_{x,y} \text{CAM}(x,y) \cdot M(x,y)}{\sum_{x,y} \text{CAM}(x,y)}$$
