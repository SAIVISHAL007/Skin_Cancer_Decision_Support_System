# Deep Learning Based Decision Support System for Skin Cancer Diagnosis

> **Final-Year B.Tech Capstone Project — Research Decision Support Prototype**  
> *Notice: Not for unsupervised clinical diagnostic use. Designed for clinical decision support, academic review, and publication evaluation.*

---

## 1. Project Overview & Identity

- **Project Title**: Deep Learning Based Decision Support System for Skin Cancer Diagnosis
- **Foundational Base Paper**: *"A hybrid approach for accurate skin lesion segmentation using LEDNet and Swin-UMamba"* (Muhammad Ahtsam Naeem et al., *Scientific Reports*, 2026. DOI: `10.1038/s41598-026-38056-y`).
- **Core Investigation**: Investigates whether a segmentation-guided, multimodal (dermoscopic images + clinical metadata), and explainable pipeline improves skin lesion classification, cost-sensitive clinical safety, and uncertainty-aware selective referral compared to conventional image-only classification.

---

## 2. Complete End-to-End Architecture

```
                  DERMOSCOPIC IMAGE (RGB)
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
   [ConvNeXt-Tiny Stream]            [Swin-Tiny Stream]
   Local Morphological Features      Global Contextual Attention
            │                                 │
            └────────────────┬────────────────┘
                             │
                             ▼
              [Multi-Head Cross-Attention Fusion]
              (Query: Swin │ Key/Value: ConvNeXt)
                             │
                             ▼
         [Multi-Modal Joint Concatenation & Norm]
                             ▲
                             │ (32-dim Embedding)
                 [Clinical Metadata MLP Branch]
                 Patient Age, Sex, Anatomical Site
                             │
                             ▼
              [Calibrated 7-Class Classifier Head]
              Temperature Scaling + Cost-Sensitive Loss
                             │
            ┌────────────────┼────────────────┐
            ▼                ▼                ▼
   [Diagnostic Probs]  [MC-Dropout Engine]  [Grad-CAM Saliency]
   Top-1 / Top-3       Epistemic Variance   Visual Attention
   Prediction          Aleatoric Entropy    + Lesion Boundary
            │                │                │
            └────────────────┼────────────────┘
                             │
                             ▼
             [Clinical Decision Support Dashboard]
             Automated Abstention / Referral Protocol
```

---

## 3. Repository Structure

```
C:\skin_cancer_cdss
├── api/
│   ├── __init__.py
│   └── main.py                     # FastAPI REST API backend (health, /predict)
├── configs/
│   ├── classification.yaml         # Training & backbone hyperparameters
│   ├── data.yaml                   # HAM10000 / ISIC dataset & split specs
│   ├── experiments.yaml            # Experiment matrix & ablation studies (RQ1-RQ7)
│   ├── hardware.yaml               # RTX 3050 GPU & AMP configurations
│   ├── model.yaml                  # Model architectures & head specs
│   └── segmentation.yaml           # Swin-UMamba segmentation settings
├── datasets/
│   └── ham10000/                   # 10,015 dermoscopic images & metadata
├── experiments/
│   ├── checkpoints/                # Saved best model weights (.pt)
│   ├── configs/
│   │   └── fold_assignments.json  # 5-fold leakage-free stratified group assignments
│   └── logs/                       # Experiment telemetry and ablation reports
├── scripts/
│   ├── check_env.py                # Hardware, CUDA, and dependency verification
│   ├── download_data.py            # Kaggle automated dataset ingestion
│   ├── prepare_ham10000_splits.py  # Leakage-free 5-fold split generator
│   ├── run_ablations.py            # Automated ablation test runner (RQ1-RQ7)
│   └── train_multimodal.py         # End-to-end multi-task training pipeline
├── src/
│   ├── backbones/                  # ConvNeXt, Swin Transformer & factory
│   ├── classification/             # Multi-task model, classifier head, Focal & Cost-sensitive losses
│   ├── data/                       # HAM10000 Dataset, transforms, split logic
│   ├── evaluation/                 # Balanced accuracy, Macro-F1, Melanoma sensitivity & specificity
│   ├── fusion/                     # Cross-attention module & Metadata MLP
│   ├── segmentation/               # Swin-UMamba, pure-PyTorch Mamba SSM, UNet, Dice-BCE loss
│   ├── uncertainty/                # Monte Carlo Dropout & Clinical Abstention policy
│   └── xai/                        # Grad-CAM heatmap generator & boundary overlay
├── tests/
│   └── unit/                       # 15 automated pytest suites covering every stage
├── ui/
│   └── app.py                      # Interactive Streamlit clinical Viva dashboard
├── run_system.bat                  # One-click verification and launch script
└── requirements.txt                # Pinned dependency requirements
```

---

## 4. Setup & Quick Start

### 1. Verification & Testing
```powershell
cd C:\skin_cancer_cdss

# Run hardware and dependency verification
python scripts/check_env.py

# Run all 15 unit tests
pytest tests/unit/
```

### 2. Launch Interactive Clinical Viva Dashboard
```powershell
streamlit run ui/app.py
```
> Access at `http://localhost:8501`. Enables interactive testing of uploaded dermoscopic images, metadata tuning, real-time Swin-UMamba segmentation, Grad-CAM visual explanations, and uncertainty quantification.

### 3. Launch REST API Server
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
> Interactive Swagger documentation available at `http://localhost:8000/docs`.

### 4. Train Multimodal Network on Folds
```powershell
python scripts/train_multimodal.py
```

### 5. Run Ablation Experiments (RQ1 - RQ7)
```powershell
python scripts/run_ablations.py --experiment all
```

---

## 5. Verification Status

- [x] **Phase 0**: Environment & NVIDIA RTX 3050 GPU verified (CUDA 12.1, PyTorch 2.5.1).
- [x] **Phase 1**: 10,015 HAM10000 images downloaded & indexed; zero-leakage 5-fold stratified group splits verified.
- [x] **Phase 2**: Swin-UMamba segmentation architecture with pure-PyTorch bidirectional Mamba SSM + UNet baselines implemented.
- [x] **Phase 3**: Dual ConvNeXt + Swin vision streams with Cross-Attention + Patient Metadata MLP fusion.
- [x] **Phase 4**: Calibrated 7-class head with Focal & Cost-Sensitive loss (5x penalty for missed Melanoma).
- [x] **Phase 5**: Epistemic & aleatoric uncertainty via MC Dropout + clinical referral policy.
- [x] **Phase 6**: Explainable AI (Grad-CAM + neon boundary contour overlay).
- [x] **Phase 7**: FastAPI REST API and interactive Streamlit Viva dashboard integrated.
- [x] **Phase 8**: Automated ablation study engine (`run_ablations.py`) and 15-test unit verification suite passing 100%.
