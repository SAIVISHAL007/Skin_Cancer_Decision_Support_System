# Review & Conference Presentation Outline (12 Slides)

## Slide 1: Project Title & Research Vision
- **Title:** Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis
- **Core Innovation:** Zero-Leakage `384×384` ConvNeXt–Swin Ensembles + Uncertainty-Guided Selective Triage + Authenticated Two-Way Patient–Physician Web Portal

## Slide 2: Four Flaws in Existing Skin Cancer AI Papers (Verified from Literature Audit)
1. **Binary Simplification:** Islam et al. (*Sci. Rep.*, 2026: `81.28%` img / `91.11%` +meta) and Khasanah et al. (*IJRCS*, 2026: `91.20%`, `0.9714` AUC) only solve **2-class** binary detection, not multi-class cancer subtype diagnosis.
2. **Image-Level Split Leakage:** `HAM10000` has `10,015` photos of `7,470` lesions; ungrouped 80/20 splits (e.g., Kanat et al., *Biomedicines*, 2026: `95.1%`; Supriya & Krishnan, 2026: `96.15%`) leak duplicate lesion views into the test set.
3. **Missing Clinical Classes & Smartphone Shift:** 7-class `HAM10000` omits invasive **SCC** and **RASH** and degrades on smartphone photos.
4. **Metadata Shortcut Confounding:** Feeding age/sex/site into neural logits introduces demographic bias.

## Slide 3: Our Dual-Track `384×384` Architecture
- **Stage 1–2:** Edge-guided lesion ROI isolation (building on Naeem et al., *Sci. Rep.*, 2026) + native `384×384` input + **8-view Dihedral D4 Test-Time Augmentation**.
- **Track A (`v2.9` 7-Class `HAM10000` Specialist):** `ConvNeXt-Small (0.25)` + `Swin-Base (0.40)` + `ConvNeXt-Base (0.35)` for strict zero-leakage benchmarking.
- **Track B (`v2.5 + v2.6` 9-Class Clinical Ensemble):** `ConvNeXt-Small (0.50)` + `Swin-Base (0.50)` across **7 datasets (`24,185` images)** adding **SCC** and **RASH**.

## Slide 4: Zero-Leakage Multi-Domain Dataset Protocol (`24,185` Images)
- `18,689` Train / `5,496` Unseen Validation across `HAM10000` (`10,015`), `Fitzpatrick17k` (`5,216`), `ISIC Step-2` (`2,622`), `PAD-UFES-20` smartphone (`2,298`), `Derm7pt` (`1,974`), `ISIC Rare` (`1,295`), and `ISIC 9-Class` (`765`).
- Programmatically verified **`0` group/lesion overlap**, **`0` source-ID overlap**, **`0` path overlap**, and **`0` overlap** with external real-world test photos.

## Slide 5: Why Metadata Is Stored in the Portal Instead of Neural Logits
- Neural forward passes enforce **`0.0000000000`** probability sensitivity to age, sex, and body site edits.
- Patient metadata (Age, Sex, Site, Duration, Itching/Bleeding/Growth) is displayed on a dedicated **"Patient Metadata Reference (0% AI Bias)"** card for the reviewing dermatologist.

## Slide 6: Track A Results — Zero-Leakage `HAM10000` (`n = 1,997`)
- Solo `384×384` models: `ConvNeXt-Small` (`87.43%`), `Swin-Base` (`87.78%`), `ConvNeXt-Base` (`87.98%`).
- **3-Model Ensemble (`v2.9`):** **`88.93%` Top-1** *(95% CI: `87.53%–90.24%`)* | **`0.9822` Macro ROC-AUC** *(95% CI: `0.9763–0.9867`)* | **`99.20%–99.30%` Top-3**.
- Statistically significant gain over standalone backbones (**$p = 0.0050$** and **$p = 0.0165$**, exact McNemar test); `BCC` reaches **`91.51%` sensitivity / `0.9967` AUC**.

## Slide 7: How Selective CDSS Triage Reaches `96.37%–98.00%` Zero-Leakage Accuracy
- A CDSS does not guess blindly on ambiguous lesions — it flags low-confidence / narrow-margin cases for the dermatologist:
  - `100%` automated coverage (`0%` deferred): **`88.93%`** Top-1
  - `95%` coverage (`5%` deferred at $\tau = 0.48$): **`91.30%`** Top-1 (`86.60%` BalAcc)
  - `85%` coverage (`15%` deferred): **`94.81%`** Top-1 (`90.54%` BalAcc)
  - `80%` coverage (`20%` deferred): **`96.37%`** Top-1 (`92.64%` BalAcc)
  - `70%` coverage (`30%` deferred): **`98.00%`** Top-1 (`94.06%` BalAcc)

## Slide 8: Track B Results — 9-Class Generalization Across 7 Datasets (`n = 5,496`)
- **Overall (`5,496` unseen images):** **`79.26%` Top-1** *(95% CI: `78.15%–80.33%`)* | **`97.03%` Top-3** | **`76.16%` BalAcc** | **`0.9731` Macro AUC** | **`0.0264` ECE**.
- Strong clinical performance on newly added classes: **SCC** (`70.65%` Sens, `96.92%` Spec, `0.9691` AUC) and **RASH** (`85.40%` Sens, `98.16%` Spec, `0.9926` AUC).
- Smartphone cohort (`PAD-UFES-20`, `n=460`): **`78.91%` Top-1 / `98.04%` Top-3**.

## Slide 9: Blind External Real-World Stress Test (`45` Unseen Web Photos)
- **Track B (`9-Class Clinical`):** `23/41 (56.1%)` Top-1 | **`34/41 (82.9%)` Top-3** (`SCC: 8/10` Top-3).
- **Track A (`7-Class HAM10000`):** `19/31 (61.3%)` Top-1 | **`28/31 (90.3%)` Top-3**, but `0/10` on `SCC` (proving why 9-Class is essential in the live portal).

## Slide 10: Explainable AI & Quantitative Attribution Validation
- Grad-CAM & Score-CAM heatmaps overlaid with segmented lesion contours + inside-lesion attribution mass ratio.
- Automated **A/B/C** morphological cues (Asymmetry, Border compactness, CIELAB Color variegation) with honest non-fabrication of physical Diameter (mm) and Evolution.

## Slide 11: Live Two-Way Patient & Dermatology Department Web Portal
- **`/patient` (Private Patient Dashboard):** Individual `PBKDF2-HMAC-SHA256` signup/login, photo + symptom submission, row-isolated case tracking, printable physician report.
- **`/doctor` (Skin Cancer Dept. Workspace):** Risk-prioritized triage queue, `Original`/`ROI`/`Grad-CAM`/`Mask` viewer, live `9-Class` ↔ `7-Class` re-analysis, physician diagnosis override/confirm & patient sign-off.

## Slide 12: Summary, Limitations & Reproducibility
- Honest boundaries: Ultra-rare out-of-taxonomy lesions (`MCC`) require uncertainty deferral; prospective multi-center reader trials are next.
- Open, deterministic, test-verified engineering (`23/23` `pytest` checks passing, `0.0000000000` MC-Dropout eval determinism, GitHub Release `v2.9`).
