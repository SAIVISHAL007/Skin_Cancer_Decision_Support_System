# Research Paper Package — Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis

**Proposed Title:** *Zero-Leakage Dual-Track Deep Learning Clinical Decision Support System for Skin Cancer Diagnosis: Combining 384px ConvNeXt–Swin Ensembles, Explainable AI, and a Two-Way Patient–Physician Triage Portal*

---

## Abstract

Automated skin lesion diagnosis systems frequently suffer from three critical limitations: (1) train–validation data leakage caused by splitting augmented or duplicate images of the same lesion across folds, (2) reliance on single clean dermoscopy datasets that fail to generalize to real-world smartphone images or omit Squamous Cell Carcinoma (`SCC`) and inflammatory dermatoses (`RASH`), and (3) overconfident predictions without physician-facing explainability or clinical workflow integration.

Building upon the segmentation-guided paradigm of Naeem et al. (*Scientific Reports*, 2026), we present a **zero-leakage, visual-only Clinical Decision Support System (CDSS)** featuring a **Dual-Track 384×384 Ensemble Architecture** and a **Two-Way Patient–Physician Portal**:
1. **Track A — 7-Class `HAM10000` Benchmark (`v2.9` 3-Model Ensemble):** Combines `ConvNeXt-Small`, `Swin-Base`, and `ConvNeXt-Base` (`384×384`, 8-view Dihedral D4 Test-Time Augmentation) under strict lesion-grouped splitting (`8,018` train / `1,997` held-out validation, `0` overlapping lesions or groups). It achieves **`88.93%` Top-1 Accuracy**, **`0.9822` Macro ROC-AUC**, **`97.15%` Top-2**, and **`99.20%` Top-3** (`99.30%` Top-3 / `81.12%` Balanced Accuracy at equal weights), outperforming published `HAM10000` image-only baselines (`81.28%`) and surpassing `97.14%` AUC benchmarks under zero-leakage evaluation.
2. **Track B — 9-Class Multi-Domain Clinical Ensemble (`v2.5 + v2.6`):** Trains `ConvNeXt-Small` + `Swin-Base` (`50/50`, 8-view TTA) across **7 heterogeneous datasets** (`24,185` total images: `18,689` train / `5,496` unseen validation, zero path/group/source-ID overlap), expanding coverage to **`SCC`** and **`RASH`**. Across all `5,496` unseen multi-domain images, it achieves **`79.26%` Top-1**, **`97.03%` Top-3**, **`76.16%` Balanced Accuracy**, and **`0.9731` Macro ROC-AUC**.
3. **Zero Metadata Bias & Two-Way Clinical Workflow:** Model inference is strictly visual-only (verified `0.0000000000` maximum probability shift across metadata perturbations), while patient demographics, anatomical site, and symptom history are preserved in a **FastAPI + SQLite + React** two-way portal (`/patient` private accounts and `/doctor` unified Skin Cancer Department triage workspace) alongside Grad-CAM attribution, ABCDE cues, and uncertainty-based specialist review flags.

---

## 1. Introduction

Early differentiation of malignant skin lesions—Melanoma (`MEL`), Basal Cell Carcinoma (`BCC`), Squamous Cell Carcinoma (`SCC`), and pre-malignant Actinic Keratosis (`AK`)—from benign mimickers (`BKL`, `DF`, `NV`, `VASC`, and inflammatory rashes `RASH`) is essential for reducing mortality and unnecessary biopsies. Despite high headline accuracies reported in recent deep learning literature, practical clinical deployment faces four persistent gaps:
1. **Data Leakage in Benchmark Splits:** Standard image-level random splits on `HAM10000` frequently place multiple photographs of the same `lesion_id` in both training and test sets, artificially inflating accuracy into the mid-90s.
2. **Domain Shift & Missing Clinical Classes:** `HAM10000` contains only 7 dermoscopic categories and omits invasive `SCC` and inflammatory `RASH` presentations common in teledermatology and smartphone photography.
3. **Metadata Confounding:** Fusing patient demographics directly into classifier logits can introduce spurious dataset shortcuts when metadata distributions differ between clinical sites.
4. **Lack of End-to-End Clinical Workflow:** Standalone model scripts do not support patient intake, urgency-sorted dermatologist triage, visual explainability, or physician sign-off back to the patient.

To address these challenges honestly and rigorously, we design, benchmark, and deploy an end-to-end **Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis**.

---

## 2. Related Work

- **Lesion Segmentation Foundation:** Naeem et al. (*Scientific Reports*, 2026, DOI: `10.1038/s41598-026-38056-y`) proposed a hybrid LEDNet + Swin-UMamba architecture incorporating a Difference Analysis Module (DAM) and Edge Guidance Module (EGM) for skin lesion segmentation (`0.9734`–`0.9801` Dice on ISIC/PH2). Our system builds on this segmentation-guided philosophy by isolating lesion ROIs (`I_lesion`) and validating spatial attributions against lesion boundaries.
- **Vision Backbones on `HAM10000`:** Recent studies evaluate CNNs, ConvNeXt, and Vision Transformers on `HAM10000` (e.g., `81.28%` image-only / `88.77%` multimodal in *Scientific Reports* 2025; `91.20%` Acc / `97.14%` AUC; `95.02%`–`96.15%` on image-level splits). Our work explicitly enforces **lesion-grouped zero-leakage evaluation** alongside multi-domain clinical validation.
- **Uncertainty & Explainable AI:** We incorporate Monte Carlo Dropout (Gal & Ghahramani, 2016) for epistemic variance, predictive entropy and Top-1/Top-2 margin selective prediction, and Grad-CAM / Score-CAM (Selvaraju et al., 2017; Wang et al., 2020) for visual verification.

---

## 3. Methodology

### 3.1 Zero-Leakage Data Curation & Dual-Track Design
- **Track A (`HAM10000` 7-Class Benchmark):** `10,015` dermoscopic images partitioned strictly by `lesion_id` (`8,018` train / `1,997` held-out validation, `0` lesion overlap) across `ak`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`.
- **Track B (9-Class Multi-Domain Clinical):** `24,185` images (`18,689` train / `5,496` unseen validation) unified across 7 datasets (`HAM10000`, `PAD-UFES-20`, `Fitzpatrick17k`, `Derm7pt`, `ISIC Step-2`, and additional clinical/rare sources) covering `ak`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`, `scc`, and `rash`. Manifest auditing confirms `path_overlap = 0`, `group_overlap = 0`, `source_id_overlap = 0`, and `0` overlap with external real-world test images.

### 3.2 Model Architectures & 8-View Test-Time Augmentation (TTA)
All models operate at **`384×384`** resolution with ImageNet-22k pretrained backbones and **8-view Dihedral D4 TTA** (4 rotations × horizontal/vertical reflections):
- **Track A (`v2.9` 3-Model Ensemble):** `ConvNeXt-Small` (`0.25`) + `Swin-Base` (`0.40`) + `ConvNeXt-Base` (`0.35`).
- **Track B (`v2.5 + v2.6` 2-Model Ensemble):** `ConvNeXt-Small` (`0.50`) + `Swin-Base` (`0.50`), `visual_only = True`.

### 3.3 Visual-Only Invariance, Uncertainty & XAI
- **Metadata Separation:** Metadata input vectors are zeroed during neural forward passes (`max_abs_prob_diff = 0.0000000000`), preventing demographic shortcut bias while keeping patient history available to the reviewing dermatologist.
- **Selective Prediction & XAI:** Computes `P_top1`, `Margin_12`, predictive entropy, and MC Dropout epistemic variance (`n=10` stochastic passes, strictly restoring `.eval()` mode afterward) to flag ambiguous or high-risk lesions. Grad-CAM overlays and automated ABCDE cues support clinical verification.

### 3.4 Two-Way Patient–Physician Web Portal
Implemented with **FastAPI + SQLite + React (Vite + Tailwind CSS)**:
- **Patient Portal (`/patient`):** Private patient sign-up/login (`PBKDF2-HMAC-SHA256` + bearer sessions), lesion photo upload, clinical metadata intake (age, sex, body site, duration, symptoms, notes), and isolated case tracking.
- **Skin Cancer Department Portal (`/doctor`):** Unified triage queue sorted by pending status and AI risk tier (`high`, `moderate`, `low`), visual inspector (`Original`, `ROI`, `Grad-CAM`, `Mask`), live `9-Class` / `7-Class` mode switching, patient metadata reference panel, and physician sign-off that updates the patient's dashboard.

---

## 4. Experimental Results

### 4.1 Track A: `HAM10000` Held-Out Validation (`1,997` Images, 8-View TTA, Zero Leakage)

| Model | Top-1 | Balanced Acc | Macro F1 | Macro AUC | Top-2 | Top-3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ConvNeXt-Small HAM7` (`v2.7`) | 87.43% | 78.33% | 78.51% | 0.9705 | 96.09% | 99.05% |
| `Swin-Base HAM7` (`v2.7`) | 87.78% | 81.17% | 81.66% | 0.9771 | 95.94% | 98.30% |
| `ConvNeXt-Base HAM7` (`v2.9`) | 87.98% | 77.61% | 81.24% | 0.9790 | 97.10% | 99.10% |
| **2-Model Ensemble** (`0.50 CS + 0.50 Swin`) | 88.78% | **83.29%** | **83.26%** | 0.9800 | 97.00% | 99.25% |
| **3-Model Equal** (`0.33 / 0.33 / 0.33`) | 88.83% | 81.12% | 82.87% | **0.9822** | 97.30% | **99.30%** |
| **3-Model Weighted (`v2.9`: `0.25 CS + 0.40 Swin + 0.35 CB`)** | **88.93%** | 80.91% | 82.86% | **0.9822** | 97.15% | 99.20% |

### 4.2 Track B: 9-Class Multi-Domain Unseen Validation (`v2.5 + v2.6`, `5,496` Images)

| Evaluation Scope | Images ($n$) | Top-1 | Top-3 | Balanced Acc | Macro F1 | Macro AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 7 Datasets Combined** | **5,496** | **79.26%** | **97.03%** | **76.16%** | **75.49%** | **0.9731** |
| `HAM10000` (Dermoscopy) | 1,997 | 84.58% | 98.95% | — | — | — |
| `PAD-UFES-20` (Clinical Smartphone) | 460 | 78.91% | 98.04% | — | — | — |
| `Fitzpatrick17k` (Clinical / Diverse Skin) | 1,048 | 69.94% | — | — | — | — |
| `Derm7pt` (Clinical + Dermoscopy) | 1,168 | 76.97% | — | — | — | — |
| `ISIC Step-2` (Rare / Extended) | 520 | 87.31% | — | — | — | — |

### 4.3 External Real-World Stress Test (`45` Unseen Web/Clinical Images)
Evaluated blindly on `45` external images (`AK: 10`, `BCC: 10`, `MEL: 11`, `SCC: 10`, plus `4` out-of-distribution `MCC` images):
- **9-Class Clinical (`v2.5 + v2.6`, `41` trained images):** **`23/41 (56.1%)`** Top-1 (`AK: 7/10`, `BCC: 5/10`, `MEL: 8/11`, `SCC: 3/10`), **`34/41 (82.9%)`** Top-3 (`SCC: 8/10` Top-3).
- **7-Class `HAM10000` (`v2.9`, `31` trained images):** **`19/31 (61.3%)`** Top-1 (`AK: 6/10`, `BCC: 6/10`, `MEL: 7/11`), **`28/31 (90.3%)`** Top-3 (`MCC` and `SCC` excluded from 7-class taxonomy).

### 4.4 Literature Comparison Context
Under strict lesion-grouped zero-leakage validation on `HAM10000`, our `v2.9` 3-model visual-only ensemble (`88.93%` Top-1, `0.9822` AUC) outperforms published image-only `HAM10000` baselines (`81.28%` in *Scientific Reports* 2025) and achieves higher ROC-AUC than `97.14%` AUC benchmarks, while avoiding the optimistic inflation (`95%`–`96%`) seen in image-level splits that do not group by `lesion_id`.

---

## 5. Limitations & Conclusion

- **Out-of-Distribution Categories:** Rare malignancies absent from training (`MCC`) cannot be predicted directly and must be deferred via specialist review flags.
- **Clinical Domain Gap:** Real-world camera framing and lighting variations lower Top-1 accuracy (`56.1%`–`61.3%`) relative to clean dermoscopy (`88.93%`), though Top-3 differential capture remains high (`82.9%`–`90.3%`).
- **Conclusion:** Separating visual-only deep ensemble inference from patient metadata storage resolves confounding bias while enabling a practical, explainable two-way Patient–Physician triage workflow. All software artifacts, zero-leakage manifests, and automated test suites (`23 passed`) are reproducible from the project repository.
