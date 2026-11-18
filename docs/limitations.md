# Scientific Limitations & Scope of Use

## 1. Research Decision-Support Scope (Non-Clinical Status)

This system is a **research decision-support prototype** developed for academic evaluation (B.Tech CSE AI & ML capstone), experimental benchmarking, and conference-paper investigation. It is **not** an autonomous medical device and **never** replaces a dermatologist, clinical dermoscopy, excisional/punch biopsy, or histopathological confirmation.

---

## 2. Dataset & Taxonomy Limitations

1. **7-Class HAM10000 Taxonomy vs. Full Clinical Oncology Spectrum:**
   - HAM10000 contains seven diagnostic categories (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
   - **Squamous Cell Carcinoma (SCC):** In the ISIC/HAM10000 standard, invasive Squamous Cell Carcinoma is not a separate 8th class; precancerous Actinic Keratosis and intraepithelial Squamous Cell Carcinoma in situ (Bowen's disease) are grouped under `akiec`. Our UI and API explicitly surface this mapping and compute a keratinocytic scale/erythema biomarker index so clinicians and evaluators understand how SCC-spectrum lesions map onto `akiec` and `bcc`.
   - **Ultra-Rare Neuroendocrine Tumors (e.g., Merkel Cell Carcinoma — MCC):** MCC is absent from HAM10000. When macroscopic clinical photos of MCC (which present as firm, erythematous-to-violaceous shiny nodules) are uploaded, a 7-class softmax classifier is forced to project onto visually adjacent classes (`vasc`, `bcc`, or `df`). Our system addresses this via an Out-of-Distribution (OOD) nodular/erythema warning rather than claiming native supervised MCC classification.
2. **Demographic & Skin-Tone Bias:**
   - HAM10000 predominantly comprises fair-skinned European/Australian populations (Fitzpatrick skin types I–III). Model performance on darker skin phototypes (Fitzpatrick IV–VI) or acral/subungual lesions is unverified and requires dedicated multi-ethnic clinical validation before any clinical deployment.

---

## 3. Domain Shift: Dermoscopy vs. Macroscopic Clinical/Web Photographs

- HAM10000 images are acquired using polarized/contact dermatoscopes with controlled magnification and illumination.
- Real-world clinical or web photographs (e.g., smartphone or DSLR macro photos) differ in focal length, specular flash reflection, shadow gradients, and surrounding background skin.
- While Shades-of-Gray Color Constancy, Mask-Conditioned ROI cropping, and 4-View TTA improve cross-domain robustness, macroscopic photographs remain out-of-domain relative to contact dermoscopy.

---

## 4. Segmentation, Metadata & Explainability Limitations

1. **Segmentation Adaptation & Pseudo-Supervision:**
   - Native `mamba-ssm` CUDA kernels are replaced on Windows by our documented PyTorch Selective State Space fallback (`BidirectionalMambaBlock`).
   - Because HAM10000 does not ship with pixel-level ground-truth masks for all `10,015` images, Stage-1 segmentation during HAM10000 multi-task training utilizes morphological CIELAB/Otsu supervision (`src/segmentation/postprocess.py`).
2. **Metadata Incompleteness:**
   - HAM10000 includes only `age`, `sex`, and `localization`. Critical clinical history—such as lesion evolution (`E` in ABCDE), physical diameter in millimeters (`D` in ABCDE), ulceration/bleeding history, and family history—is unavailable in the dataset and is explicitly labeled `"Unavailable"` in the UI/API.
3. **Explainability (XAI) Caveat:**
   - Grad-CAM and Score-CAM heatmaps visualize spatial feature attribution of the neural network. High inside-lesion attribution mass confirms reduced background-artifact reliance, but **does not prove clinical reasoning** or histological correctness.
