# Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis — Review Deck (12 Slides)

## Slide 1: Title, Team & Institution
- **Project Title:** Deep Learning Based Clinical Decision Support System for Skin Cancer Diagnosis
- **Team Members (ANITS — CSE (AI & ML)):**
  1. Lekkala Pushpa (`A23126552161` — Team Leader)
  2. Chelluri. Sai Vishal (`A23126552137`)
  3. Mondi. Naga Durgaramesh (`A23126552272`)
  4. Bodasingi. Devi Sri Prasad (`A23126552135`)
- **Guide:** Mr. M Sundarababu, Assistant Professor, M.Tech,(Ph.D)
- **College & Dept:** Anil Neerukonda Institute of Technology & Sciences (ANITS), CSE (AI & ML)

## Slide 2: Four Gaps in Existing Skin Cancer AI Papers
1. **Binary Simplification:** Islam et al. (*Sci. Rep.*, 2026) and Khasanah et al. (*IJRCS*, 2026) only solve **2-class** detection (`81.28%–91.20%`), not multi-class cancer subtype diagnosis.
2. **Image-Level Split Leakage:** `HAM10000` has `10,015` images of `7,470` lesions; ungrouped splits (e.g., Kanat et al., 2026: `95.1%`; Supriya & Krishnan, 2026: `96.15%`) leak duplicate lesion views.
3. **Missing Clinical Classes & Smartphone Shift:** 7-class `HAM10000` omits **SCC** and **RASH** and degrades on smartphone photos.
4. **Metadata Confounding & Missing Workflow:** Fusing metadata into logits introduces bias; standalone scripts lack a two-way patient–doctor portal.

## Slide 3: Dual-Track `384×384` Ensemble Architecture
- **Track A (7-Class `HAM10000` Benchmark):** `ConvNeXt-Small (0.25)` + `Swin-Base (0.40)` + `ConvNeXt-Base (0.35)` with **8-view Dihedral D4 TTA**.
- **Track B (9-Class Multi-Domain Clinical):** `ConvNeXt-Small (0.50)` + `Swin-Base (0.50)` across **7 datasets (`24,185` images)** adding **SCC** and **RASH**.

## Slide 4: Zero-Leakage Dataset & MD5 / Perceptual Hash Audit
- `18,689` Train / `5,496` Unseen Val across `HAM10000`, `Fitzpatrick17k`, `ISIC Step-2`, `PAD-UFES-20`, `Derm7pt`, `ISIC Rare`, and `ISIC 9-Class`.
- **`0`** `group_id` / `source_image_id` / `image_path` overlap; **`0` exact MD5 overlap** (`0.20%` `dHash`) between `HAM10000 val` and all other training cohorts; only `0.03%` MD5 / `0.24%` `dHash` across all `24,185` multi-source images.

## Slide 5: Why Metadata Powers Physician Review Instead of Neural Logits
- Neural forward passes exclude metadata (`visual_only=True`) so predictions depend purely on lesion morphology.
- Patient metadata (Age, Sex, Site, Duration, Symptoms) is stored in SQLite and shown on a **"Patient Metadata Reference (0% AI Bias)"** card for the dermatologist.

## Slide 6: Track A Results — Zero-Leakage `HAM10000` (`n = 1,997`)
- **3-Model Weighted Ensemble:** **`88.93%` Top-1** *(95% CI: `87.53%–90.24%`)* | **`0.9822` Macro AUC** *(95% CI: `0.9763–0.9867`)* | **`0.0245` AURC** | **`99.20%–99.30%` Top-3**.
- Statistically significant over solo `ConvNeXt-Small` (**$p = 0.0050$**) and `Swin-Base` (**$p = 0.0165$**, exact McNemar); `BCC` reaches **`91.51%` Sens / `0.9967` AUC**.

## Slide 7: 1-View vs. 8-View D4 TTA Ablation & Hardware Benchmark
- 8-view TTA boosts Top-1 from `88.38%` → **`88.93%`** (`+0.55%`, and `+1.10%` on `ConvNeXt-Small`), BalAcc `79.99%` → **`80.91%`**, and lowers AURC `0.0255` → **`0.0245`**.
- **RTX 3050 (6 GB VRAM):** Track B (`137.09M` params) runs in `38.4 ms` (1-view) / `309.1 ms` (8-TTA) at `1,241 MB` VRAM; Track A (`225.09M` params) runs in `57.1 ms` / `440.5 ms` at `1,458 MB` VRAM.

## Slide 8: Selective Triage — Reaching `96.37%–98.00%` Zero-Leakage Accuracy
- Deferring the `20%` lowest-confidence cases to `/doctor` lifts Track A Top-1 to **`96.37%`** and intercepts **`66/104 (63.5%)`** of malignant false negatives (`84/104 = 80.8%` at `70%` coverage / `98.00%` Top-1).

## Slide 9: Track B Results — 9-Class Across 7 Datasets (`n = 5,496`)
- **Overall:** **`79.26%` Top-1** *(95% CI: `78.15%–80.33%`)* | **`97.03%` Top-3** | **`76.16%` BalAcc** | **`0.9731` AUC** | **`0.0264` ECE**.
- **SCC** (`70.65%` Sens, `0.9691` AUC), **RASH** (`85.40%` Sens, `0.9926` AUC), Smartphone `PAD-UFES-20` (`78.91%` Top-1 / `98.04%` Top-3).

## Slide 10: Blind External Real-World Stress Test (`45` Unseen Web Photos)
- **Track B (9-Class):** `23/41 (56.1%)` Top-1 | **`34/41 (82.9%)` Top-3** (`SCC: 8/10` Top-3).
- **Track A (7-Class):** `19/31 (61.3%)` Top-1 | **`28/31 (90.3%)` Top-3** (`0/10` on `SCC`, confirming why 9-Class is the clinical default).

## Slide 11: Live Two-Way Patient & Dermatology Department Web Portal
- **`/patient`:** Private `PBKDF2-HMAC-SHA256` signup/login, lesion + symptom intake, isolated tracking, printable doctor report.
- **`/doctor`:** Unified Skin Cancer Dept. triage queue, `Original`/`ROI`/`Grad-CAM`/`Mask` viewer, ABCDE cues, `9-Class` ↔ `7-Class` switch, physician sign-off.

## Slide 12: Limitations, Conclusion & Reproducibility
- Out-of-taxonomy rare malignancies (`MCC`) rely on uncertainty deferral; prospective multi-center reader trials are next.
- Fully verified codebase (`23/23` `pytest` checks passing, GitHub Release `v2.9`).
