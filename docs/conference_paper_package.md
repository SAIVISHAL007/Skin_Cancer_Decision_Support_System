# Research Paper Package — Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis

**Title:** *Zero-Leakage Dual-Track Deep Learning Clinical Decision Support System for Skin Cancer Diagnosis: High-Resolution ConvNeXt–Swin Ensembles, Selective Triage, and Two-Way Clinical Portal*

---

## Abstract

Deep learning classifiers for dermatological diagnosis face four persistent translational barriers: (1) optimistic accuracy inflation caused by image-level random splits that leak duplicate photographs of the same lesion across training and test sets, (2) restricted 7-class dermoscopy taxonomies that omit invasive Squamous Cell Carcinoma (`SCC`) and inflammatory dermatoses (`RASH`) encountered in teledermatology, (3) demographic shortcut confounding when patient metadata are fused directly into neural logits, and (4) the absence of uncertainty-aware selective deferral within an operational physician–patient workflow.

Building upon edge-guided lesion region-of-interest (ROI) isolation inspired by Naeem et al. (*Scientific Reports*, 2026), we present an end-to-end, strictly visual-only **Clinical Decision Support System (CDSS)** employing a **Dual-Track 384×384 Ensemble Architecture** with **8-view Dihedral D4 Test-Time Augmentation (TTA)**:

1. **Track A — 7-Class `HAM10000` Zero-Leakage Benchmark (`v2.9` 3-Model Ensemble):** Combines `ConvNeXt-Small`, `Swin-Base`, and `ConvNeXt-Base` (`384×384`, 8-view TTA) under strict lesion-grouped splitting (`8,018` train / `1,997` held-out validation images, `0` overlapping `lesion_id`s). Achieves **`88.93%` Top-1 Accuracy** *(95% bootstrap CI: `87.53%–90.24%`)*, **`0.9822` Macro ROC-AUC** *(95% CI: `0.9763–0.9867`)*, and **`99.20%` Top-3** (**`99.30%`** at equal weighting), significantly outperforming standalone backbones ($p = 0.0050$ vs. `ConvNeXt-Small`; $p = 0.0165$ vs. `Swin-Base`, exact McNemar test).
2. **Uncertainty-Guided Selective Triage:** Deferring the most uncertain `5%–20%` of cases to dermatologist review elevates retained zero-leakage `HAM10000` Top-1 accuracy from `88.93%` to **`91.30%–96.37%`** (**`98.00%`** at `70%` coverage).
3. **Track B — 9-Class Multi-Domain Clinical Ensemble (`v2.5 + v2.6`):** Trains `ConvNeXt-Small` + `Swin-Base` (`50/50`, 8-view TTA) across **7 heterogeneous datasets** (`24,185` total images: `18,689` train / `5,496` unseen validation, `0` group/ID/path overlap), adding invasive **`SCC`** (`0.9691` AUC) and **`RASH`** (`0.9926` AUC). Achieves **`79.26%` Top-1** *(95% CI: `78.15%–80.33%`)*, **`97.03%` Top-3**, **`0.9731` Macro ROC-AUC**, and **`0.0264` ECE**.
4. **Zero Metadata Logit Bias & Two-Way Portal:** Neural inference exhibits exact `0.0000000000` metadata sensitivity, while patient clinical history, Grad-CAM attributions, and descriptive ABCDE cues power a **FastAPI + SQLite + React** portal separating private patient accounts (`/patient`) from a unified Skin Cancer Department triage queue (`/doctor`).

---

## 1. System Architecture & Zero-Leakage Dataset Protocol

![Architecture](paper_figures/fig1_architecture.png)

### Table 1: Zero-Leakage Multi-Domain Dataset & Class Distribution (`v25_expanded_manifest.csv`)

| Dataset Source | Imaging Modality | Train | Held-Out Val | Total |
| :--- | :--- | ---: | ---: | ---: |
| `HAM10000` (Tschandl et al., 2018) | Dermoscopy (7-class) | 8,018 | 1,997 | 10,015 |
| `Fitzpatrick17k` (Groh et al., 2021) | Clinical (Diverse Phototypes) | 4,168 | 1,048 | 5,216 |
| `ISIC Step-2 Archive` (Codella et al., 2019) | Dermoscopy + Clinical | 2,102 | 520 | 2,622 |
| `PAD-UFES-20` (Pacheco et al., 2020) | Smartphone Clinical | 1,838 | 460 | 2,298 |
| `Derm7pt` (Kawahara et al., 2019) | Paired Clinical + Dermoscopy | 806 | 1,168 | 1,974 |
| `ISIC Rare Malignancy Archive` | Dermoscopy + Clinical | 1,036 | 259 | 1,295 |
| `ISIC 9-Class Curated Subset` | Dermoscopy + Clinical | 721 | 44 | 765 |
| **Total Unified Multi-Domain** | **0 Group / ID / Path Overlap** | **18,689** | **5,496** | **24,185** |

**9-Class Taxonomic Counts (`Train / Held-Out Val`):**
- `nv`: `6,613 / 2,082` | `mel`: `2,339 / 774` | `bcc`: `2,246 / 593` | `rash`: `2,000 / 500` | `ak`: `1,690 / 442` | `bkl`: `1,574 / 466` | `scc`: `1,142 / 293` | `df`: `675 / 212` | `vasc`: `410 / 134`

---

## 2. Quantitative Results

### Table 2: Track A — Zero-Leakage `HAM10000` 7-Class Validation (`n = 1,997`, 8-View D4 TTA)

| Model (`384×384`, Zero Metadata) | Top-1 | Balanced Acc | Macro F1 | Macro AUC | Top-2 | Top-3 | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1: ConvNeXt-Small` (`v2.7`) | 87.43% | 78.33% | 78.51% | 0.9705 | 96.09% | 99.05% | 0.0403 |
| `M2: Swin-Base` (`v2.7`) | 87.78% | 81.17% | 81.66% | 0.9771 | 95.94% | 98.30% | 0.0294 |
| `M3: ConvNeXt-Base` (`v2.9`) | 87.98% | 77.61% | 81.24% | 0.9790 | 97.10% | 99.10% | 0.0354 |
| **2-Model Ensemble** (`0.50 M1 + 0.50 M2`) | 88.78% | **83.29%** | **83.26%** | 0.9800 | 97.00% | 99.25% | — |
| **3-Model Equal** (`1/3` each) | 88.83% | 81.12% | 82.87% | **0.9822** | **97.30%** | **99.30%** | — |
| **3-Model Weighted (`v2.9`: `0.25/0.40/0.35`)** | **88.93%** | 80.91% | 82.86% | **0.9822** | 97.15% | 99.20% | 0.0516 |

- **2,000-Resample Bootstrap 95% CIs (`v2.9`):** Top-1 `[87.53%, 90.24%]` | Balanced Acc `[77.22%, 84.29%]` | Macro AUC `[0.9763, 0.9867]`
- **Exact McNemar Significance (`v2.9` vs. Solo Backbones):** vs. `M1` ($69$ vs. $39$ discordant wins, **$p = 0.0050$**); vs. `M2` ($54$ vs. $31$ wins, **$p = 0.0165$**); vs. `M3` ($56$ vs. $37$ wins, $p = 0.0614$).

![Confusion Matrices](paper_figures/fig2_confusion_matrices.png)

![ROC Curves](paper_figures/fig3_roc_curves.png)

### Table 3: Per-Class Diagnostic Performance Across Track A (`n = 1,997`) and Track B (`n = 5,496`)

| Class | Track A $n$ | Sens (%) | Spec (%) | F1 (%) | AUC | Track B $n$ | Sens (%) | Spec (%) | F1 (%) | AUC |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| **AK** | 70 | 65.71 | 99.17 | 69.70 | 0.9749 | 442 | 68.78 | 98.24 | 72.81 | 0.9717 |
| **BCC** | 106 | 91.51 | 99.05 | 87.78 | 0.9967 | 593 | 76.56 | 97.43 | 77.41 | 0.9759 |
| **BKL** | 222 | 79.28 | 97.75 | 80.37 | 0.9794 | 466 | 75.54 | 97.50 | 74.58 | 0.9731 |
| **DF** | 24 | 83.33 | 99.95 | 88.89 | 0.9969 | 212 | 84.91 | 99.53 | 86.33 | 0.9863 |
| **MEL** | 221 | 67.87 | 96.57 | 69.44 | 0.9517 | 774 | 74.42 | 93.65 | 69.82 | 0.9388 |
| **NV** | 1,324 | 95.32 | 87.52 | 94.53 | 0.9764 | 2,082 | 85.01 | 94.93 | 87.95 | 0.9747 |
| **VASC** | 30 | 83.33 | 99.95 | 89.29 | 0.9996 | 134 | 64.18 | 99.09 | 63.94 | 0.9759 |
| **SCC** | — | — | — | — | — | 293 | 70.65 | 96.92 | 62.73 | 0.9691 |
| **RASH** | — | — | — | — | — | 500 | 85.40 | 98.16 | 83.81 | 0.9926 |

### Table 4: Track B — Unseen Multi-Domain Generalization by Source Dataset (`v2.5 + v2.6`)

| Validation Cohort | Unseen Images ($n$) | Top-1 | Top-3 | Balanced Acc |
| :--- | ---: | :---: | :---: | :---: |
| `ISIC Step-2 Archive` | 520 | 87.31% | 99.42% | 89.40% |
| `HAM10000` (Dermoscopy) | 1,997 | 84.58% | 98.95% | 75.59% |
| `PAD-UFES-20` (Smartphone Clinical) | 460 | 78.91% | 98.04% | 70.14% |
| `Derm7pt` (Clinical + Dermoscopy) | 1,168 | 76.97% | 97.95% | 69.61% |
| `ISIC Rare Archive` | 259 | 72.59% | 96.91% | 68.14% |
| `Fitzpatrick17k` (Diverse Skin Clinical) | 1,048 | 69.94% | 91.32% | 52.87% |
| `ISIC 9-Class Subset` | 44 | 68.18% | 84.09% | 54.91% |
| **All 7 Datasets Combined** | **5,496** | **79.26%** *(95% CI: 78.15%–80.33%)* | **97.03%** | **76.16%** |

---

## 3. Uncertainty-Guided Selective Prediction & External Real-World Stress Test

![Selective Prediction and Cross-Domain Performance](paper_figures/fig4_selective_and_domains.png)

### Table 5: Uncertainty-Guided Selective Prediction (Coverage vs. Retained Zero-Leakage Accuracy)

| Automated Coverage | Deferred to `/doctor` | Track A $\tau_{\text{conf}}$ | Track A Top-1 | Track A BalAcc | Track B $\tau_{\text{conf}}$ | Track B Top-1 | Track B BalAcc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100%** | 0% | 0.26 | 88.93% | 80.91% | 0.18 | 79.26% | 76.16% |
| **95%** | 5% | 0.48 | **91.30%** | 86.60% | 0.43 | 81.54% | 79.08% |
| **90%** | 10% | 0.56 | **93.16%** | 88.33% | 0.49 | 83.66% | 81.82% |
| **85%** | 15% | 0.65 | **94.81%** | 90.54% | 0.54 | 85.74% | 83.67% |
| **80%** | 20% | 0.73 | **96.37%** | **92.64%** | 0.58 | 87.47% | 85.75% |
| **75%** | 25% | 0.79 | **97.13%** | **93.17%** | 0.62 | 88.96% | 87.18% |
| **70%** | 30% | 0.84 | **98.00%** | **94.06%** | 0.66 | **90.64%** | **89.20%** |

### External Real-World Stress Test (`45` Unseen Web/Clinical Images)
- **Track B (`9-Class Clinical v2.5+v2.6`, `41` trained images):** **`23/41 (56.1%)`** Top-1 (`AK: 7/10`, `BCC: 5/10`, `MEL: 8/11`, `SCC: 3/10`) and **`34/41 (82.9%)`** Top-3 (`SCC: 8/10` Top-3). Disabling Shades-of-Gray color constancy on raw 384px camera photos improved Top-3 capture from `80.5%` to `82.9%`.
- **Track A (`7-Class HAM10000 v2.9`, `31` trained images):** **`19/31 (61.3%)`** Top-1 (`AK: 6/10`, `BCC: 6/10`, `MEL: 7/11`) and **`28/31 (90.3%)`** Top-3 (`0/10` on `SCC` due to 7-class exclusion).

---

## 4. Verified Literature Comparison (2023–2026)

| Study | Task & Dataset | Split Hygiene | Reported Acc / BalAcc | ROC-AUC | Clinical Portal |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Naeem et al. (2026)** *Sci. Rep.* | Segmentation Only (`ISIC-17/18`, `PH2`) | Disjoint Test | 0.9734–0.9801 DSC | — | None |
| **Islam et al. (2026)** *Sci. Rep.* | **2-Class** Suspicious vs. Benign (`79k` UK) | Patient-Grouped | 81.28% (Img) / 91.11% (+Meta) | 0.8943 / 0.9406 | None |
| **Khasanah et al. (2026)** *IJRCS* | **2-Class** Benign vs. Malignant (`13.2k`) | Hash-Deduplicated | 91.20% Acc | 0.9714 | None |
| **Gururaj et al. (2023)** *IEEE Access* | 7-Class `HAM10000` (`DenseNet169`) | Sample Reduction | 91.20% Acc | — | None |
| **Kanat et al. (2026)** *Biomedicines* | 7-Class `HAM10000` (`224×224` + SVM) | 80/20 Image Split | 95.10% Acc | 0.9903 | None |
| **Al Sakib et al. (2026)** *Digital Health* | 7-Class `HAM10000` (`EffNetB0 + RF`) | 5-Fold CV | 95.02% Acc | 0.97–0.99 | 1-Way Flask |
| **Supriya & Krishnan (2026)** *LGPR* | 7-Class `HAM10000` (`SAM + SMOTE`) | Image Split | 96.15% Acc | — | None |
| **Ours — Track A (`v2.9`, 100% Cov.)** | **7-Class `HAM10000` (`384×384`)** | **0-Lesion Overlap** | **88.93%** *(Top-3: 99.30%)* | **0.9822** | **2-Way Auth Portal** |
| **Ours — Track A (80%–70% Selective)** | **7-Class `HAM10000` + Triage Deferral** | **0-Lesion Overlap** | **96.37%–98.00%** | **0.9822** | **2-Way Auth Portal** |
| **Ours — Track B (`v2.5 + v2.6`)** | **9-Class Across 7 Datasets (`24,185`)** | **0-Group/ID Overlap** | **79.26%** *(Top-3: 97.03%)* | **0.9731** | **2-Way Auth Portal** |
