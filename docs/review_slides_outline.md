# Review & Conference Presentation Outline (10 Slides)

## Slide 1: Title & Project Identity
- **Title:** Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis
- **Key Pillars:** Zero-Leakage 384px Ensembles + Explainable AI + Two-Way Patient–Physician Portal

## Slide 2: Clinical Problem & Why Existing Papers Overstate Accuracy
- Random image-level splits on `HAM10000` leak duplicate `lesion_id` images across train/val (inflating scores to 95%+).
- `HAM10000`-only models miss **SCC** and **RASH** and struggle on smartphone/clinical photos.
- Fusing patient metadata directly into classifier logits creates demographic shortcut bias.

## Slide 3: Our Solution — Dual-Track Architecture
- **Track A (`v2.9` 7-Class `HAM10000` Specialist):** `ConvNeXt-Small` + `Swin-Base` + `ConvNeXt-Base` (`384×384`, 8-view TTA) for fair paper benchmarking.
- **Track B (`v2.5 + v2.6` 9-Class Clinical Ensemble):** `ConvNeXt-Small` + `Swin-Base` trained across **7 datasets** (`24,185` images) for real-world clinical use (adds `SCC` & `RASH`).

## Slide 4: Zero Metadata Bias + 2-Way Metadata Justification
- AI model is **100% visual-only** (`0.0000000000` probability shift when metadata changes).
- Patient metadata (Age, Sex, Site, Duration, Symptoms) is stored in SQLite **for the reviewing dermatologist**, justifying the Clinical Decision Support workflow without biasing AI predictions.

## Slide 5: Track A Results — Zero-Leakage `HAM10000` (`1,997` Val Images)
- `ConvNeXt-Small`: `87.43%` Top-1 | `0.9705` AUC
- `Swin-Base`: `87.78%` Top-1 | `0.9771` AUC
- `ConvNeXt-Base`: `87.98%` Top-1 | `0.9790` AUC
- **3-Model Ensemble (`v2.9`):** **`88.93%` Top-1 | `0.9822` AUC | `97.15%` Top-2 | `99.20%` Top-3** (`99.30%` Top-3 equal weights)

## Slide 6: Track B Results — 7-Dataset Multi-Domain (`5,496` Unseen Images)
- **All 7 Datasets Combined:** **`79.26%` Top-1 | `97.03%` Top-3 | `76.16%` BalAcc | `0.9731` AUC**
- Per-domain Top-1: `HAM10000` (`84.58%`), `PAD-UFES-20` (`78.91%`), `Fitzpatrick17k` (`69.94%`), `Derm7pt` (`76.97%`), `ISIC Step-2` (`87.31%`).

## Slide 7: External Real-World Stress Test (`45` Unseen Web Photos)
- **9-Class Clinical (`v2.5 + v2.6`):** `23/41 (56.1%)` Top-1 | **`34/41 (82.9%)` Top-3** (`SCC: 8/10` Top-3).
- **7-Class `HAM10000` (`v2.9`):** `19/31 (61.3%)` Top-1 | **`28/31 (90.3%)` Top-3**.
- Untrained `MCC` (`4` images) safely triggers Specialist Review Flag.

## Slide 8: Explainable AI & Uncertainty Quantification
- Grad-CAM spatial overlays + Lesion Segmentation ROI + Automated ABCDE cues.
- Top-1/Top-2 margin, Predictive Entropy, and MC Dropout epistemic variance flag ambiguous cases for urgent dermatologist review.

## Slide 9: Live Two-Way Patient & Doctor Web Portal
- **`/patient`:** Private patient signup/login, lesion upload, symptom history, and confirmed doctor feedback.
- **`/doctor`:** Unified Skin Cancer Dept. triage queue, Original/ROI/Grad-CAM/Mask viewer, `9-Class`/`7-Class` mode switch, and one-click clinical sign-off.

## Slide 10: Conclusion & Future Scope
- Verified, reproducible codebase (`23/23` automated tests passing), GitHub Release `v2.9`.
- Future: Expanding `SCC` and rare malignancy (`MCC`) clinical training cohorts.
