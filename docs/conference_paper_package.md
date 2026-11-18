# Conference-Paper Support Package

**Title:** *Segmentation-Guided Multimodal Deep Learning with Cross-Attention Fusion, Calibrated Uncertainty, and Explainable AI for Skin Lesion Decision Support*

---

## Abstract

Automated skin lesion classification in dermoscopy is frequently degraded by surrounding background artifacts (hair, ruler marks, vignettes), severe class imbalance across diagnostic categories, lack of patient clinical context, and overconfident neural network predictions on ambiguous cases. Building upon the edge-guided hybrid segmentation paradigm of LEDNet and Swin-UMamba (Naeem et al., *Scientific Reports*, 2026), we investigate an end-to-end, six-stage multimodal clinical decision-support pipeline evaluated on the 7-class HAM10000 benchmark (`10,015` images across `7,470` unique lesions). First, a hybrid Swin-UMamba segmentation module with Difference Analysis (DAM) and Edge Guidance (EGM) isolates the lesion boundary to construct a mask-conditioned region of interest ($I_{\text{lesion}} = I \odot M$). Second, dual-domain visual representations—combining local morphological features from ConvNeXt-Tiny and global structural context from Swin-Tiny—are fused via multi-head Cross-Attention with authentic clinical metadata (`age`, `sex`, `localization`). Third, we integrate malignancy-prioritized Focal/Cost-Sensitive learning, validation-derived Temperature Scaling calibration, Monte Carlo Dropout epistemic uncertainty, and Top-1/Top-2 margin selective prediction to trigger specialist-review flags on ambiguous lesions. Finally, Grad-CAM and Score-CAM attributions are quantitatively validated via inside-vs-outside lesion attribution mass ratios. Using strict lesion-grouped stratification (`StratifiedGroupKFold`, zero `lesion_id` leakage), our experiments evaluate seven research questions (RQ1–RQ7), demonstrating improved balanced accuracy, macro ROC-AUC, and malignant lesion sensitivity while providing transparent uncertainty-aware deferral.

---

## 1. Introduction

Skin cancer—encompassing malignant melanoma (`mel`), basal cell carcinoma (`bcc`), and squamous cell carcinoma / actinic keratosis spectrum lesions (`akiec`)—requires early and accurate differentiation from benign mimickers such as melanocytic nevi (`nv`), benign keratosis (`bkl`), dermatofibroma (`df`), and vascular lesions (`vasc`). Conventional single-stream CNN or Vision Transformer classifiers trained on raw dermoscopic images face four practical obstacles:
1. **Spurious Background Correlations:** Models frequently attend to dark dermatoscope vignettes, gel bubbles, or ruler markings rather than internal lesion morphology.
2. **Complementary Local-Global Visual Scales:** Fine-grained local textures (e.g., hyperkeratotic scale in AK/SCC, arborizing vessels in BCC, atypical pigment networks in melanoma) require localized convolutional inductive biases, whereas global asymmetry and border irregularity benefit from long-range self-attention.
3. **Unimodal Blindness:** Image-only classifiers ignore authentic demographic and anatomical site priors (`age`, `sex`, `localization`) that clinicians routinely incorporate.
4. **Silent Failure Under Uncertainty:** Standard softmax outputs are poorly calibrated and lack principled selective-prediction mechanisms to flag ambiguous or out-of-distribution (OOD) cases for specialist review.

To address these gaps without overclaiming autonomous diagnostic capability, we design and experimentally evaluate a **6-stage segmentation-guided multimodal decision-support prototype**.

---

## 2. Related Work

- **Lesion Segmentation:** Naeem et al. (*Scientific Reports*, 2026, DOI: `10.1038/s41598-026-38056-y`) introduced a hybrid LEDNet + Swin-UMamba architecture combining a Difference Analysis Module (DAM), ConvLSTM multi-scale refinement, and an Edge Guidance Module (EGM), reporting published Dice Similarity Coefficients (DSC) of `0.9734` on ISIC-2017, `0.9753` on ISIC-2018, and `0.9801` on PH2. *Note: Those segmentation numbers are the published benchmarks of Naeem et al. (2026); our study adapts their segmentation concepts for downstream mask-conditioned classification on HAM10000.*
- **CNN & Transformer Dermoscopy Classifiers:** ResNet-50, DenseNet-169, ConvNeXt (Liu et al., 2022), and Swin Transformer (Liu et al., 2021) have been widely benchmarked on ISIC datasets, but typically operate on unmasked images with simple feature concatenation.
- **Uncertainty & Explainability in Medical Imaging:** Gal & Ghahramani (2016) established Monte Carlo Dropout for epistemic uncertainty, Guo et al. (2017) introduced Temperature Scaling for probability calibration, and Selvaraju et al. (2017) / Wang et al. (2020) formulated Grad-CAM and Score-CAM for visual attribution.

---

## 3. Methodology

Our architecture implements six sequential functional stages:
1. **Stage 1 (Edge-Guided Segmentation):** `HybridLEDNetSwinUMamba` (`src/segmentation/lednet.py`, `swin_umamba.py`, `dam.py`, `egm.py`) predicts lesion mask probabilities $M$ and boundary logits $E$ supervised by $\mathcal{L}_{\text{seg}} = \mathcal{L}_{\text{Dice+BCE}} + \mathcal{L}_{\text{EGM}}$.
2. **Stage 2 (Mask-Conditioned ROI Isolation):** Computes $I_{\text{lesion}} = I \odot M$ (`src/segmentation/roi.py`), supporting Configuration A (`raw`), Configuration B (`masked_full`), and Configuration C (`crop`), coupled with Shades-of-Gray Color Constancy ($p=6$) to normalize illumination across clinical and dermoscopic domains.
3. **Stage 3 (Multimodal Dual-Domain Feature Extraction):** Extracts local features $F_{\text{local}} \in \mathbb{R}^{768}$ via `ConvNeXt-Tiny`, global features $F_{\text{global}} \in \mathbb{R}^{768}$ via `Swin-Tiny`, and clinical metadata embeddings $F_{\text{meta}} \in \mathbb{R}^{32}$ via `MetadataMLP`.
4. **Stage 4 (Cross-Attention Visual-Clinical Fusion):** Computes $\text{CrossAttn}(Q=F_{\text{global}}W_Q, K=F_{\text{local}}W_K, V=F_{\text{local}}W_V)$ and concatenates the attended visual representation with $F_{\text{meta}}$ before batch normalization and classification.
5. **Stage 5 (Calibrated Classification, Uncertainty & Selective Prediction):** Optimizes malignancy-boosted Focal / Cost-Sensitive loss, applies validation-fitted Temperature Scaling ($T$), outputs TOP-1 and TOP-3 differential candidates, and evaluates $P_{\text{top1}}$, $\text{Margin}_{12}$, predictive entropy $H(p)$, and MC Dropout variance against validation thresholds to trigger *"High Diagnostic Uncertainty — Specialist Review Recommended"*.
6. **Stage 6 (Explainable AI & Quantitative Attribution Validation):** Generates Grad-CAM and Score-CAM overlays and measures the Inside-Lesion Attribution Mass Ratio (`src/xai/evaluation.py`).

---

## 4. Experimental Setup

- **Dataset:** HAM10000 (`10,015` images, `7,470` unique lesions, 7 classes).
- **Zero-Leakage Protocol:** 5-fold `StratifiedGroupKFold` grouped by `lesion_id` (`0` overlapping lesions between train and validation folds).
- **Hardware & Environment:** Windows 11, Python 3.11.9, PyTorch 2.5.1+cu121, NVIDIA GeForce RTX 3050 (6 GB VRAM), mixed-precision FP16 training.

---

## 5. Results, Ablation Studies & Limitations

All quantitative results, baseline comparisons (Baselines A–F vs. Proposed System), ablation studies (RQ1–RQ7), calibration reliability metrics, coverage-risk selective prediction tables, and failure-case analyses are automatically generated by `scripts/generate_report.py` and stored in:
- `experiments/logs/complete_experiment_suite.json`
- `experiments/logs/tables_summary.md`
- `experiments/figures/`

See `docs/limitations.md` for a comprehensive discussion of dataset taxonomy constraints (including `akiec`/SCC spectrum mapping and MCC out-of-distribution handling), skin-tone representation limits, and non-clinical prototype boundaries.
