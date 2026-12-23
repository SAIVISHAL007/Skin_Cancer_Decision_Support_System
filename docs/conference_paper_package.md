# Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis

**Team Members (ANITS — Dept. of CSE (AI & ML)):**
1. Lekkala Pushpa (`A23126552161` — Team Leader)
2. Chelluri. Sai Vishal (`A23126552137`)
3. Mondi. Naga Durgaramesh (`A23126552272`)
4. Bodasingi. Devi Sri Prasad (`A23126552135`)

**Project Guide:** Mr. M Sundarababu, Assistant Professor, M.Tech,(Ph.D)  
**Institution:** Anil Neerukonda Institute of Technology & Sciences (ANITS), Department of Computer Science and Engineering (AI & ML)

---

## Abstract

Deep learning classifiers for dermatological diagnosis face four persistent translational barriers: (1) optimistic accuracy inflation caused by image-level random splits that leak duplicate photographs of the same lesion across training and test sets, (2) restricted 7-class dermoscopy taxonomies that omit invasive Squamous Cell Carcinoma (`SCC`) and inflammatory dermatoses (`RASH`) encountered in teledermatology, (3) demographic shortcut confounding when patient metadata are fused directly into neural logits, and (4) the absence of uncertainty-aware selective deferral within an operational physician–patient workflow.

Building upon edge-guided lesion region-of-interest (ROI) isolation inspired by Naeem et al. (*Scientific Reports*, 2026), we present a zero-leakage, visual-only **Clinical Decision Support System (CDSS)** employing a **Dual-Track 384×384 Ensemble Architecture** with **8-view Dihedral D4 Test-Time Augmentation (TTA)**:
- **Track A (7-Class `HAM10000` Zero-Leakage Benchmark, `1,997` held-out images):** Combines `ConvNeXt-Small` (`0.25`) + `Swin-Base` (`0.40`) + `ConvNeXt-Base` (`0.35`), achieving **`88.93%` Top-1** *(95% CI: `87.53%–90.24%`)*, **`0.9822` Macro ROC-AUC** *(95% CI: `0.9763–0.9867`)*, **`0.0245` AURC**, and **`99.20%` Top-3** (**`99.30%`** equal-weight), significantly outperforming standalone backbones ($p=0.0050$ and $p=0.0165$, exact McNemar test). Selective deferral (`20%–30%`) raises retained Top-1 to **`96.37%–98.00%`** while intercepting **`63.5%–80.8%`** of malignant false-negative errors.
- **Track B (9-Class Multi-Domain Clinical Ensemble, `5,496` unseen images across 7 datasets):** Combines `ConvNeXt-Small` (`0.50`) + `Swin-Base` (`0.50`), adding **`SCC`** (`0.9691` AUC) and **`RASH`** (`0.9926` AUC), achieving **`79.26%` Top-1** *(95% CI: `78.15%–80.33%`)*, **`97.03%` Top-3**, **`0.9731` Macro AUC**, and **`0.0264` ECE**.
- **Two-Way Clinical Portal:** Metadata are excluded from neural logits to prevent demographic bias and reserved for physician review inside a **FastAPI + SQLite + React** portal (`/patient` private accounts & `/doctor` Skin Cancer Department triage queue).

---

## 1. Cross-Dataset Hash Audit & Data Provenance (`24,185` Images)

![Architecture](paper_figures/fig1_architecture.png)

- **Metadata & ID Disjointness:** `0` `group_id` overlap, `0` `source_image_id` overlap, `0` `image_path` overlap, and `0` overlap between `HAM10000` validation (`1,997`) and all other training cohorts.
- **MD5 + 64-bit Perceptual Hash (`dHash`) Audit Across All `24,185` Files:**
  - `HAM10000 val` vs. all non-HAM10000 training images: **`0` exact MD5 overlaps (`0.00%`)**, `4` `dHash` collisions (`0.20%`).
  - Across all 7 combined datasets (`18,689` train vs. `5,496` val): `8` exact MD5 (`0.03%`) and `59` `dHash` (`0.24%`) collisions.
- **Derm7pt Split Note:** Paired clinical + dermoscopic views follow patient-grouped partitioning where the held-out evaluation cohort (`1,168`) is larger than training (`806`).

| Dataset Source | Imaging Modality | Train | Held-Out Val | Total |
| :--- | :--- | ---: | ---: | ---: |
| `HAM10000` | Dermoscopy (7-class) | 8,018 | 1,997 | 10,015 |
| `Fitzpatrick17k` | Clinical (Diverse Phototypes) | 4,168 | 1,048 | 5,216 |
| `ISIC Step-2 Archive` | Dermoscopy + Clinical | 2,102 | 520 | 2,622 |
| `PAD-UFES-20` | Smartphone Clinical | 1,838 | 460 | 2,298 |
| `Derm7pt` | Paired Clinical + Dermoscopy | 806 | 1,168 | 1,974 |
| `ISIC Rare Archive` | Dermoscopy + Clinical | 1,036 | 259 | 1,295 |
| `ISIC 9-Class Subset` | Dermoscopy + Clinical | 721 | 44 | 765 |
| **All 7 Datasets** | **0 Group / ID Overlap** | **18,689** | **5,496** | **24,185** |

---

## 2. Quantitative Results, Ablations & Hardware Profile

### Table 2: Track A — Zero-Leakage `HAM10000` 7-Class Validation (`n = 1,997`, 8-View D4 TTA)

| Model (`384×384`) | Top-1 | BalAcc | Macro F1 | Macro AUC | Top-2 | Top-3 | ECE | Brier | AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1: ConvNeXt-Small` | 87.43% | 78.33% | 78.51% | 0.9705 | 96.09% | 99.05% | 0.0403 | 0.1889 | 0.0389 |
| `M2: Swin-Base` | 87.78% | 81.17% | 81.66% | 0.9771 | 95.94% | 98.30% | **0.0294** | 0.1831 | 0.0347 |
| `M3: ConvNeXt-Base` | 87.98% | 77.61% | 81.24% | 0.9790 | 97.10% | 99.10% | 0.0354 | 0.1750 | 0.0264 |
| `2-Model (0.50 M1 + 0.50 M2)` | 88.78% | **83.29%** | **83.26%** | 0.9800 | 97.00% | 99.25% | 0.0496 | 0.1700 | 0.0283 |
| `3-Model Equal (1/3 each)` | 88.83% | 81.12% | 82.87% | **0.9822** | **97.30%** | **99.30%** | 0.0549 | 0.1627 | **0.0243** |
| **`3-Model Weighted (0.25/0.40/0.35)`** | **88.93%** | 80.91% | 82.86% | **0.9822** | 97.15% | 99.20% | 0.0516 | **0.1620** | 0.0245 |

### Table 3: Per-Class Sensitivity, Specificity, F1, and ROC-AUC Across Track A (`1,997`) & Track B (`5,496`)

| Class | Tr.A $n$ | Tr.A Sens | Tr.A Spec | Tr.A F1 | Tr.A AUC | Tr.B $n$ | Tr.B Sens | Tr.B Spec | Tr.B F1 | Tr.B AUC |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| **AK** | 70 | 65.71% | 99.17% | 69.70% | 0.9749 | 442 | 68.78% | 98.24% | 72.81% | 0.9717 |
| **BCC** | 106 | 91.51% | 99.05% | 87.78% | 0.9967 | 593 | 76.56% | 97.43% | 77.41% | 0.9759 |
| **BKL** | 222 | 79.28% | 97.75% | 80.37% | 0.9794 | 466 | 75.54% | 97.50% | 74.58% | 0.9731 |
| **DF** | 24 | 83.33% | 99.95% | 88.89% | 0.9969 | 212 | 84.91% | 99.53% | 86.33% | 0.9863 |
| **MEL** | 221 | 67.87% | 96.57% | 69.44% | 0.9517 | 774 | 74.42% | 93.65% | 69.82% | 0.9388 |
| **NV** | 1,324 | 95.32% | 87.52% | 94.53% | 0.9764 | 2,082 | 85.01% | 94.93% | 87.95% | 0.9747 |
| **VASC** | 30 | 83.33% | 99.95% | 89.29% | 0.9996 | 134 | 64.18% | 99.09% | 63.94% | 0.9759 |
| **SCC** | — | — | — | — | — | 293 | 70.65% | 96.92% | 62.73% | 0.9691 |
| **RASH** | — | — | — | — | — | 500 | 85.40% | 98.16% | 83.81% | 0.9926 |

![Confusion Matrices](paper_figures/fig2_confusion_matrices.png)
![ROC Curves](paper_figures/fig3_roc_curves.png)

### Table 4: Ablation (`1-View` vs. `8-View D4 TTA`) & RTX 3050 Hardware Profile

| Configuration | 1-View Top-1 | 8-TTA Top-1 | 8-TTA BalAcc | 8-TTA AURC |
| :--- | :---: | :---: | :---: | :---: |
| `M1: ConvNeXt-Small` | 86.33% | 87.43% (+1.10) | 78.33% (+2.74) | 0.0389 |
| `M2: Swin-Base` | 87.23% | 87.78% (+0.55) | 81.17% (+0.95) | 0.0347 |
| `M3: ConvNeXt-Base` | 87.58% | 87.98% (+0.40) | 77.61% (+0.52) | 0.0264 |
| **`3-Model Weighted`** | **88.38%** | **88.93% (+0.55)** | **80.91% (+0.92)** | **0.0245** |

- **RTX 3050 (6 GB VRAM) Measured Runtime:**
  - **Track B (2-Model, 9-Class):** `137.09M` params | `38.4 ms/img` (1-view) | `309.1 ms/img` (8-TTA) | `1,241.0 MB` peak VRAM
  - **Track A (3-Model, 7-Class):** `225.09M` params | `57.1 ms/img` (1-view) | `440.5 ms/img` (8-TTA) | `1,457.6 MB` peak VRAM

### Table 5: Selective Prediction & Malignant False-Negative Interception

| Automated Coverage | Track A Top-1 | Track A BalAcc | Track A Mal. FN Caught | Track B Top-1 | Track B BalAcc | Track B Mal. FN Caught |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100%** | 88.93% | 80.91% | 0 / 104 (0.0%) | 79.26% | 76.16% | 0 / 561 (0.0%) |
| **95%** | 91.30% | 86.60% | 20 / 104 (19.2%) | 81.54% | 79.08% | 89 / 561 (15.9%) |
| **90%** | 93.16% | 88.33% | 38 / 104 (36.5%) | 83.66% | 81.82% | 161 / 561 (28.7%) |
| **85%** | 94.81% | 90.54% | 53 / 104 (51.0%) | 85.74% | 83.67% | 229 / 561 (40.8%) |
| **80%** | **96.37%** | **92.64%** | **66 / 104 (63.5%)** | 87.47% | 85.75% | **288 / 561 (51.3%)** |
| **70%** | **98.00%** | **94.06%** | **84 / 104 (80.8%)** | **90.64%** | **89.20%** | **375 / 561 (66.8%)** |

![Selective Prediction and Cross-Domain Performance](paper_figures/fig4_selective_and_domains.png)
