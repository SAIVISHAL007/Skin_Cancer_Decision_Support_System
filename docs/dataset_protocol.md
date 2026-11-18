# Dataset Protocol, Leakage Prevention & Domain Transfer

## 1. Primary Classification Dataset: HAM10000

- **Source:** Human Against Machine with 10000 training images (`HAM10000`, Tschandl et al., *Scientific Data*, 2018).
- **Total Verified Images:** `10,015` dermoscopic images across `7,470` distinct physical lesions (`lesion_id`).
- **Seven Diagnostic Categories (`dx`):**
  1. `nv` — Melanocytic nevi (`6,705` images, `66.95%`)
  2. `mel` — Melanoma (`1,113` images, `11.11%`)
  3. `bkl` — Benign keratosis-like lesions (`1,099` images, `10.97%`)
  4. `bcc` — Basal cell carcinoma (`514` images, `5.13%`)
  5. `akiec` — Actinic keratoses and intraepithelial carcinoma / Bowen's disease (`327` images, `3.27%`)
  6. `vasc` — Vascular lesions (`142` images, `1.42%`)
  7. `df` — Dermatofibroma (`115` images, `1.15%`)

---

## 2. Mandatory Lesion-Level Leakage Prevention (`src/data/splits.py`)

Because multiple dermoscopic images in HAM10000 frequently belong to the same physical lesion (`lesion_id`), random image-level splitting causes severe train-to-test data leakage.

- **Implementation:** `StratifiedGroupKFold(n_splits=5)` grouped by `group = lesion_id` and stratified by `dx`.
- **Persisted Artifact:** `experiments/configs/fold_assignments.json`.
- **Automated Verification (`tests/unit/test_data_pipeline.py`):**
  - **Zero Group Overlap:** $\text{Lesions}_{\text{train}} \cap \text{Lesions}_{\text{val}} = \emptyset$ across all 5 folds (`0` overlapping `lesion_id`s verified).
  - **Fold 0 Split:** `8,012` training images (`5,976` unique lesions) and `2,003` validation images (`1,494` unique lesions).

---

## 3. Authentic Metadata Protocol (`src/data/ham10000_dataset.py`)

Only authentic metadata fields present in `HAM10000_metadata.csv` are used:
1. **`age`:** Continuous value normalized by training statistics; missing values (`57` records in HAM10000) are imputed using the training-fold median (`50.0` years).
2. **`sex`:** One-hot encoded across `["male", "female", "unknown"]`, where `"unknown"` explicitly serves as the missingness indicator.
3. **`localization`:** One-hot encoded across all 14 anatomical localization categories including `"unknown"` as the explicit missingness indicator.

No unavailable clinical attributes (such as family history, lesion diameter in mm, or longitudinal evolution) are fabricated.

---

## 4. Segmentation-to-Classification Domain Transfer (Section 6)

- The foundational base paper (Naeem et al., *Scientific Reports* 2026) trains and evaluates segmentation on **ISIC-2017**, **ISIC-2018**, and **PH2**.
- In our pipeline, Stage-1 segmentation and morphological CIELAB/Otsu boundary refinement (`src/segmentation/postprocess.py`) generate predicted lesion masks for **HAM10000** images as well as external clinical photographs.
- **Domain Shift & Practical Effect:**
  - Dermoscopic images in HAM10000 exhibit dark corner scope vignettes, hair artifacts, ruler markings, and variable illumination.
  - External clinical/web photographs exhibit macroscopic camera flash, oblique angles, and non-dermoscopic lighting.
  - To mitigate domain shift during transfer, our pipeline applies **Shades-of-Gray Color Constancy** (`src/data/transforms.py`, Minkowski norm $p=6$), morphological black-hat hair removal, spatial vignette suppression, and **4-View Test-Time Augmentation (TTA)**.
