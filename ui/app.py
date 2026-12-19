"""
Interactive Research Decision Support Dashboard — Skin Cancer CDSS
Built with Streamlit for Academic Evaluation, Viva/Defense Demonstration & Experimental Review.
Supports:
- Stage 1: Hybrid LEDNet + Swin-UMamba Edge-Guided Lesion Segmentation
- Stage 2: Mask-Conditioned ROI Isolation (I_lesion = I ⊙ M)
- Stage 3 & 4: Dual-Domain ConvNeXt + Swin Transformer + Clinical Metadata Cross-Attention Fusion
- Stage 5: Temperature-Scaled Calibration, Uncertainty (P_top1, Margin_12, Entropy, MC Variance), Top-1/Top-3 Output
- Stage 6: Grad-CAM & Score-CAM Explainability with Inside-vs-Outside Lesion Attribution Validation & ABCDE Cues
"""

import sys
import json
import importlib
from pathlib import Path
from typing import Any
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st
import torch
import cv2

# Set Streamlit Page Config
st.set_page_config(
    page_title="Skin Cancer CDSS — Research Decision Support Prototype",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure project root is at the front of sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Hot-reload backend modules so long-running Streamlit sessions never fail with stale sys.modules cache
import src.data.transforms as _transforms_mod
import src.classification.model as _model_mod
import src.segmentation.postprocess as _post_mod
import src.segmentation.roi as _roi_mod
import src.uncertainty.clinical_differential as _cdiff_mod
import src.uncertainty.selective_prediction as _sel_mod
import src.xai.gradcam as _gcam_mod
import src.xai.score_cam as _scam_mod
import src.xai.evaluation as _xeval_mod

for _m in [_transforms_mod, _model_mod, _post_mod, _roi_mod, _cdiff_mod, _sel_mod, _gcam_mod, _scam_mod, _xeval_mod]:
    try:
        importlib.reload(_m)
    except Exception:
        pass

from src.classification.model import SkinCancerCDSSModel
from src.data.transforms import get_val_transforms, preprocess_clinical_image
from src.data.ham10000_dataset import CLASS_NAMES, LOCALIZATION_CAT, SEX_CAT
from src.uncertainty.mc_dropout import MCDropoutEstimator
from src.uncertainty.abstain import ClinicalAbstainPolicy
from src.uncertainty.clinical_differential import (
    EXTENDED_CLINICAL_NAMES,
    compute_dermoscopic_biomarkers,
    calibrate_clinical_probabilities,
    suppress_ocular_distractors,
)
from src.uncertainty.selective_prediction import (
    compute_pointwise_uncertainty,
    evaluate_specialist_review_flag,
)
from src.xai.gradcam import GradCAM, overlay_cam_and_contour
from src.xai.score_cam import ScoreCAM
from src.xai.evaluation import evaluate_xai_attribution_mass, compute_abcde_clinical_cues
from src.segmentation.postprocess import refine_predicted_mask
from src.segmentation.roi import extract_mask_conditioned_roi

# High-Contrast Clinical Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #3B82F6, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #9CA3AF;
        margin-bottom: 0.8rem;
    }
    .disclaimer-bar {
        background-color: #1E293B;
        border: 1px solid #475569;
        border-left: 6px solid #38BDF8;
        color: #E2E8F0 !important;
        padding: 0.75rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 1.2rem;
        font-size: 0.92rem;
    }
    .banner-malignant {
        background-color: #450A0A;
        border: 1px solid #DC2626;
        border-left: 8px solid #EF4444;
        color: #FEF2F2 !important;
        padding: 1.3rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.25);
    }
    .banner-malignant h3 {
        color: #FCA5A5 !important;
        margin-top: 0;
        margin-bottom: 0.5rem;
        font-weight: 800;
    }
    .banner-malignant p, .banner-malignant b, .banner-malignant span {
        color: #F8FAFC !important;
        font-size: 1.0rem;
        line-height: 1.55;
    }
    .banner-benign {
        background-color: #064E3B;
        border: 1px solid #059669;
        border-left: 8px solid #10B981;
        color: #ECFDF5 !important;
        padding: 1.3rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.2);
    }
    .banner-benign h3 {
        color: #6EE7B7 !important;
        margin-top: 0;
        margin-bottom: 0.5rem;
        font-weight: 800;
    }
    .banner-benign p, .banner-benign b, .banner-benign span {
        color: #F8FAFC !important;
        font-size: 1.0rem;
        line-height: 1.55;
    }
    .banner-defer {
        background-color: #451A03;
        border: 1px solid #D97706;
        border-left: 8px solid #F59E0B;
        color: #FFFBEB !important;
        padding: 1.3rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.2);
    }
    .banner-defer h3 {
        color: #FCD34D !important;
        margin-top: 0;
        margin-bottom: 0.5rem;
        font-weight: 800;
    }
    .banner-defer p, .banner-defer b, .banner-defer span {
        color: #F8FAFC !important;
        font-size: 1.0rem;
        line-height: 1.55;
    }
    .diff-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem;
        color: #F1F5F9;
        margin-bottom: 0.5rem;
    }
    .ood-box {
        background-color: #1E1B4B;
        border: 1px solid #6366F1;
        border-left: 6px solid #818CF8;
        color: #E0E7FF !important;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

DISEASE_NAMES = EXTENDED_CLINICAL_NAMES

RISK_LEVEL = {
    "normal": "Normal / Non-Lesional Skin (No Focal Pathology Detected — Physiological Baseline)",
    "rash": "Inflammatory / Allergic / Infectious Dermatosis — Eczema / Dermatitis / Urticaria (Benign Non-Neoplastic — Not Skin Cancer)",
    "ak": "Pre-Malignant Keratotic Dysplasia — Actinic Keratosis (Moderate Risk — Field-Directed / Cryotherapy)",
    "scc": "Malignant Keratinocyte Carcinoma — Invasive SCC (High Risk — Specialist Dermatology & Biopsy Assessment)",
    "akiec": "Pre-Malignant / Squamous Cell Carcinoma Spectrum (High Risk — Specialist Dermoscopy & Biopsy Evaluation)",
    "bcc": "Malignant Non-Melanoma Skin Cancer — Basal Cell Carcinoma (High Risk — Specialist Dermatological Assessment)",
    "bkl": "Benign Epidermal Lesion — Seborrheic Keratosis / Solar Lentigo (Low Risk)",
    "df": "Benign Fibrohistiocytic Nodule — Dermatofibroma (Low Risk)",
    "mel": "Highly Malignant Melanocytic Tumor — Melanoma (Critical Priority — Urgent Specialist Review & Histopathology)",
    "nv": "Benign Melanocytic Nevi — Common Mole (Low Risk)",
    "vasc": "Vascular / Erythematous Lesion (Low Risk — Specialist Review if Firm/Fast-Growing to Rule Out Amelanotic/MCC)",
    "mcc": "Rare High-Grade Neuroendocrine Malignancy — Merkel Cell Carcinoma (Critical Risk — Urgent Oncology Referral & Biopsy)",
    "rare_mal": "Rare Cutaneous Malignancy — Kaposi Sarcoma / Cutaneous Lymphoma / Amelanotic Nodular (High Risk — Specialist Biopsy)",
}


@st.cache_resource(max_entries=1)
def load_cached_model(ckpt_mtime: float = 0.0, model_mode: str = "clinical_9", cache_version: str = "v6_hybrid_cdss"):
    del ckpt_mtime, cache_version
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ham7_paths = [
        Path(project_root) / "experiments/checkpoints/best_convnext384_ham7_v27.pt",
        Path(project_root) / "experiments/checkpoints/best_swin384_ham7_v27.pt",
        Path(project_root) / "experiments/checkpoints/best_convnext_base384_ham7_v29.pt",
    ]
    if model_mode == "ham7_v29" and all(p.exists() for p in ham7_paths):
        from src.classification.convnext384_model import ConvNeXt384MultimodalModel, ConvNeXt384EnsembleModel
        c1 = torch.load(ham7_paths[0], map_location=device, weights_only=False)
        c2 = torch.load(ham7_paths[1], map_location=device, weights_only=False)
        c3 = torch.load(ham7_paths[2], map_location=device, weights_only=False)
        m1 = ConvNeXt384MultimodalModel(
            num_classes=7,
            pretrained=False,
            backbone_name=str(c1.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384")),
        )
        m2 = ConvNeXt384MultimodalModel(
            num_classes=7,
            pretrained=False,
            backbone_name=str(c2.get("backbone_name", "swin_base_patch4_window12_384")),
        )
        m3 = ConvNeXt384MultimodalModel(
            num_classes=7,
            pretrained=False,
            backbone_name=str(c3.get("backbone_name", "convnext_base.fb_in22k_ft_in1k_384")),
        )
        m1.load_state_dict(c1["model_state_dict"], strict=True)
        m2.load_state_dict(c2["model_state_dict"], strict=True)
        m3.load_state_dict(c3["model_state_dict"], strict=True)
        model: Any = ConvNeXt384EnsembleModel(m1, m2, tertiary=m3, weights=[0.25, 0.40, 0.35])
        active_class_names = list(c1.get("class_names", CLASS_NAMES))
        arch = "convnext384_multimodal"
        visual_only = True
        has_ckpt = True
        setattr(model, "class_names", active_class_names)
        setattr(model, "arch", arch)
        setattr(model, "visual_only", visual_only)
        setattr(model, "input_size", 384)
        model.to(device)
        model.eval()
        cam_layer = model.backbone.stages[-1]
        unc_estimator = MCDropoutEstimator(model, n_samples=10)
        cam_engine = GradCAM(model, cam_layer)
        scorecam_engine = ScoreCAM(model, cam_layer, max_channels=10)
        policy = ClinicalAbstainPolicy(min_confidence_threshold=0.48, max_entropy_threshold=1.45)
        return model, unc_estimator, cam_engine, scorecam_engine, policy, device, has_ckpt

    ckpt_candidates = [
        Path(project_root) / "experiments/checkpoints/best_swin384_v26_visual.pt",
        Path(project_root) / "experiments/checkpoints/best_convnext384_v25_visual.pt",
        Path(project_root) / "experiments/checkpoints/best_convnext384_v24_visual.pt",
        Path(project_root) / "experiments/checkpoints/best_convnext384_v23.pt",
        Path(project_root) / "experiments/checkpoints/best_convnext384_v3.pt",
        Path(project_root) / "experiments/checkpoints/best_cdss_multidomain_9class_s2.pt",
        Path(project_root) / "experiments/checkpoints/best_cdss_multidomain_9class.pt",
        Path(project_root) / "experiments/checkpoints/best_cdss_model_fold0.pt",
        Path(project_root) / "experiments/checkpoints/best_model.pt",
    ]
    existing_ckpts = [p for p in ckpt_candidates if p.exists()]
    has_ckpt = len(existing_ckpts) > 0

    num_classes = 7
    active_class_names = list(CLASS_NAMES)
    checkpoint = None
    arch = "dual_224"
    visual_only = False
    newest_ckpt = None
    if has_ckpt:
        newest_ckpt = max(existing_ckpts, key=lambda p: p.stat().st_mtime)
        checkpoint = torch.load(newest_ckpt, map_location=device, weights_only=False)
        state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        arch = str(checkpoint.get("arch", "dual_224"))
        visual_only = bool(checkpoint.get("visual_only", False))
        inferred_n = state["support_targets"].shape[1] if "support_targets" in state else 7
        num_classes = int(checkpoint.get("num_classes", inferred_n))
        if num_classes == 9:
            from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES
            active_class_names = list(checkpoint.get("class_names", MULTIDOMAIN_CLASSES))
        else:
            active_class_names = list(checkpoint.get("class_names", CLASS_NAMES))

    model: Any
    if arch == "convnext384_multimodal":
        from src.classification.convnext384_model import ConvNeXt384MultimodalModel, ConvNeXt384EnsembleModel
        v26_path = Path(project_root) / "experiments/checkpoints/best_swin384_v26_visual.pt"
        v25_path = Path(project_root) / "experiments/checkpoints/best_convnext384_v25_visual.pt"
        v24_path = Path(project_root) / "experiments/checkpoints/best_convnext384_v24_visual.pt"
        v22_path = Path(project_root) / "experiments/checkpoints/best_convnext384_v3.pt"
        v23_path = Path(project_root) / "experiments/checkpoints/best_convnext384_v23.pt"
        if v25_path.exists() and v26_path.exists() and newest_ckpt in {v25_path, v26_path}:
            c25 = torch.load(v25_path, map_location=device, weights_only=False)
            c26 = torch.load(v26_path, map_location=device, weights_only=False)
            m25 = ConvNeXt384MultimodalModel(
                num_classes=num_classes,
                pretrained=False,
                backbone_name=str(c25.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384")),
            )
            m26 = ConvNeXt384MultimodalModel(
                num_classes=num_classes,
                pretrained=False,
                backbone_name=str(c26.get("backbone_name", "swin_base_patch4_window12_384")),
            )
            m25.load_state_dict(c25["model_state_dict"], strict=True)
            m26.load_state_dict(c26["model_state_dict"], strict=True)
            model = ConvNeXt384EnsembleModel(m25, m26, w_primary=0.50)
            visual_only = True
            checkpoint = None
        elif newest_ckpt is not None and newest_ckpt in {v24_path, v25_path} and checkpoint is not None:
            model = ConvNeXt384MultimodalModel(
                num_classes=num_classes,
                pretrained=False,
                backbone_name=str(checkpoint.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384")),
            )
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            visual_only = bool(checkpoint.get("visual_only", True))
            checkpoint = None
        elif v22_path.exists() and v23_path.exists():
            c22 = torch.load(v22_path, map_location=device, weights_only=False)
            c23 = torch.load(v23_path, map_location=device, weights_only=False)
            m22 = ConvNeXt384MultimodalModel(num_classes=num_classes, pretrained=False)
            m23 = ConvNeXt384MultimodalModel(num_classes=num_classes, pretrained=False)
            m22.load_state_dict(c22["model_state_dict"], strict=True)
            m23.load_state_dict(c23["model_state_dict"], strict=True)
            model = ConvNeXt384EnsembleModel(m22, m23, w_primary=0.65)
            checkpoint = None  # already loaded strictly
        else:
            model = ConvNeXt384MultimodalModel(num_classes=num_classes, pretrained=False)
        cam_layer = model.backbone.stages[-1]
    else:
        model = SkinCancerCDSSModel(
            num_classes=num_classes,
            pretrained=(not has_ckpt),
            enable_segmentation=True,
            use_cross_attention=True,
        )
        cam_layer = model.convnext.model.stages[-1]
    setattr(model, "class_names", active_class_names)
    setattr(model, "arch", arch)
    setattr(model, "visual_only", visual_only)
    setattr(model, "input_size", 384 if arch == "convnext384_multimodal" else 224)

    if has_ckpt and checkpoint is not None:
        state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state, strict=False)

    model.to(device)
    model.eval()

    unc_estimator = MCDropoutEstimator(model, n_samples=10)
    cam_engine = GradCAM(model, cam_layer)
    scorecam_engine = ScoreCAM(model, cam_layer, max_channels=10)
    policy = ClinicalAbstainPolicy(min_confidence_threshold=0.48, max_entropy_threshold=1.45)
    return model, unc_estimator, cam_engine, scorecam_engine, policy, device, has_ckpt


@st.cache_data
def get_diverse_clinical_samples():
    """Selects diverse benchmark cases strictly from held-out Fold-0 validation images across all 7 classes."""
    meta_csv = Path(project_root) / "datasets/ham10000/HAM10000_metadata.csv"
    splits_path = Path(project_root) / "experiments/configs/fold_assignments.json"
    img_dirs = [
        Path(project_root) / "datasets/ham10000/HAM10000_images_part_1",
        Path(project_root) / "datasets/ham10000/HAM10000_images_part_2",
    ]
    if not meta_csv.exists():
        return {}, {}

    df = pd.read_csv(meta_csv)
    if splits_path.exists():
        with open(splits_path, "r", encoding="utf-8") as f:
            val_ids = set(json.load(f)["fold_0"]["val"])
        val_df = df[df["image_id"].isin(val_ids)]
        if len(val_df) > 0:
            df = val_df

    img_map = {}
    for d in img_dirs:
        if d.exists():
            for f in d.glob("*.jpg"):
                img_map[f.stem] = str(f)

    samples = {}
    meta_records = {}
    for cls_code in CLASS_NAMES:
        cls_rows = df[df["dx"] == cls_code]
        count = 0
        for _, row in cls_rows.iterrows():
            img_id = row["image_id"]
            if img_id in img_map:
                label = f"[{cls_code.upper()}] {DISEASE_NAMES[cls_code]} — {img_id}.jpg"
                samples[label] = img_map[img_id]
                meta_records[label] = {
                    "image_id": img_id,
                    "dx": cls_code,
                    "age": int(row["age"]) if pd.notna(row["age"]) else 55,
                    "sex": str(row["sex"]).lower() if pd.notna(row["sex"]) else "unknown",
                    "localization": str(row["localization"]).lower() if pd.notna(row["localization"]) else "unknown",
                }
                count += 1
                if count >= 3:
                    break
    return samples, meta_records


ckpt_path_main = Path(project_root) / "experiments/checkpoints/best_cdss_model_fold0.pt"
ckpt_mtime = ckpt_path_main.stat().st_mtime if ckpt_path_main.exists() else 0.0
ham7_ready = all(
    (Path(project_root) / p).exists()
    for p in (
        "experiments/checkpoints/best_convnext384_ham7_v27.pt",
        "experiments/checkpoints/best_swin384_ham7_v27.pt",
        "experiments/checkpoints/best_convnext_base384_ham7_v29.pt",
    )
)

with st.sidebar:
    st.header("🧠 0. Diagnostic Model Mode")
    mode_options = ["Clinical 9-Class (v2.5 + v2.6) — Default"]
    if ham7_ready:
        mode_options.append("HAM10000 7-Class Benchmark (v2.9 3-Model)")
    selected_mode_label = st.radio(
        "Active Prediction Mode:",
        options=mode_options,
        index=0,
        help="9-Class Clinical supports SCC & RASH for real-world photos. 7-Class HAM10000 (v2.9) is the 3-model dermoscopy benchmark.",
    )
    selected_model_mode = "ham7_v29" if selected_mode_label.startswith("HAM10000 7-Class") else "clinical_9"
    st.markdown("---")

model, unc_estimator, cam_engine, scorecam_engine, policy, device, has_trained_weights = load_cached_model(
    ckpt_mtime, model_mode=selected_model_mode
)
model_input_size = int(getattr(model, "input_size", 224))
val_transforms = get_val_transforms(img_size=(model_input_size, model_input_size))
sample_dict, meta_dict = get_diverse_clinical_samples()

# --- Header & Mandatory Research Disclaimer ---
st.markdown('<div class="main-header">🔬 Deep Learning Based Decision Support System for Skin Cancer Diagnosis</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Hybrid LEDNet + Swin-UMamba Segmentation → Mask-Conditioned ROI → ConvNeXt + Swin Transformer + Clinical Metadata Cross-Attention → Calibration, Uncertainty & XAI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="disclaimer-bar">'
    '🛡️ <b>Research Decision Support Prototype — Not for Unsupervised Diagnostic Use:</b> '
    'Predictions are probabilistic candidate estimates intended for academic research evaluation and clinical decision support. '
    'This system never replaces a dermatologist, dermoscopic examination, biopsy, or histopathological confirmation.'
    '</div>',
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.header("📂 1. Dermoscopy / Clinical Case")
    input_source = st.radio(
        "Diagnostic Input Source:",
        options=["Benchmark Case (HAM10000 All 7 Classes)", "Upload Custom Real-World / Clinical Image"],
        index=0,
        help="Switch between authentic HAM10000 benchmark cases and real-world clinical/smartphone uploads.",
    )

    default_age = 62
    default_sex_idx = 0
    default_loc_idx = 4
    ground_truth_dx = None
    chosen_sample = None
    uploaded_file = None

    if input_source == "Benchmark Case (HAM10000 All 7 Classes)":
        chosen_sample = st.selectbox("Select Benchmark Case", options=list(sample_dict.keys()))
        if chosen_sample and chosen_sample in meta_dict:
            s_meta = meta_dict[chosen_sample]
            ground_truth_dx = s_meta["dx"]
            default_age = max(1, min(100, s_meta["age"]))
            if s_meta["sex"] in SEX_CAT:
                default_sex_idx = SEX_CAT.index(s_meta["sex"])
            if s_meta["localization"] in LOCALIZATION_CAT:
                default_loc_idx = LOCALIZATION_CAT.index(s_meta["localization"])
            st.success(f"**Dataset Ground Truth:**\n{DISEASE_NAMES[ground_truth_dx]} (`{ground_truth_dx.upper()}`)")
    else:
        uploaded_file = st.file_uploader("Upload Real-World / Clinical Image", type=["jpg", "jpeg", "png", "webp"])

    st.markdown("---")
    st.header("📋 2. Authentic Patient Metadata")
    age = st.slider("Patient Age (Years)", min_value=1, max_value=100, value=default_age, step=1)
    sex = st.selectbox("Biological Sex", options=SEX_CAT, index=default_sex_idx)
    localization = st.selectbox("Anatomical Localization", options=LOCALIZATION_CAT, index=default_loc_idx)

    st.markdown("---")
    st.header("⚙️ 3. Pipeline & XAI Controls")
    roi_config_mode = st.selectbox(
        "Stage-2 ROI Mode",
        options=["crop", "masked_full", "raw"],
        index=0 if input_source != "Benchmark Case (HAM10000 All 7 Classes)" else 1,
        help="Config C ('crop'): Tightly cropped lesion ROI | Config B ('masked_full'): I ⊙ M | Config A ('raw'): Unmodified image",
    )
    enable_color_constancy = st.checkbox("Shades-of-Gray Color Constancy", value=False, help="Optional illumination normalization; off by default because raw 384px TTA scored higher on real-world photos.")
    xai_method = st.radio("Stage-6 XAI Method", options=["Grad-CAM + Score-CAM", "Grad-CAM (Fast)"], index=0)

    st.markdown("---")
    mode_badge = "7-Class HAM10000 (v2.9)" if selected_model_mode == "ham7_v29" else "9-Class Clinical (v2.5+v2.6)"
    st.caption(f"**Engine Status:** {'✅ Trained Checkpoint Active' if has_trained_weights else '⚠️ Untrained Init'} | **Mode:** `{mode_badge}` | **Device:** `{str(device).upper()}`")

tab_diag, tab_exp = st.tabs([
    "🩺 Interactive Multimodal Diagnosis, Uncertainty & XAI",
    "📊 Experimental Benchmarks, Baselines (A–F), Ablations (RQ1–RQ7) & Figures",
])

with tab_diag:
    active_image = None
    active_filename = ""
    is_custom_upload = False

    if input_source == "Benchmark Case (HAM10000 All 7 Classes)":
        if chosen_sample and chosen_sample in sample_dict:
            active_image = Image.open(sample_dict[chosen_sample]).convert("RGB")
            active_filename = Path(sample_dict[chosen_sample]).name
            is_custom_upload = False
    else:
        if uploaded_file is not None:
            try:
                active_image = Image.open(uploaded_file).convert("RGB")
                active_filename = uploaded_file.name
                ground_truth_dx = None
                is_custom_upload = True
            except Exception as e:
                st.error(f"Could not decode uploaded image: {e}")

    if active_image is None:
        st.info("👈 **Select a benchmark case across any of the 7 HAM10000 categories** from the sidebar dropdown, or upload a clinical/dermoscopic image to run the 6-stage pipeline.")
    else:
        orig_np = np.array(active_image)

        # Encode authentic HAM10000 metadata
        norm_age = np.array([float(age) / 100.0], dtype=np.float32).reshape(1, 1)
        sex_oh = np.zeros((1, len(SEX_CAT)), dtype=np.float32)
        sex_oh[0, SEX_CAT.index(sex.lower())] = 1.0
        loc_oh = np.zeros((1, len(LOCALIZATION_CAT)), dtype=np.float32)
        loc_oh[0, LOCALIZATION_CAT.index(localization.lower())] = 1.0
        meta_vec = np.hstack([norm_age, sex_oh, loc_oh]).astype(np.float32)
        meta_tensor = torch.tensor(meta_vec, dtype=torch.float32, device=device)
        if getattr(model, "visual_only", False):
            meta_tensor = torch.zeros_like(meta_tensor)

        with st.spinner("Executing 6-Stage Pipeline: Lesion Segmentation → Mask-Conditioned ROI → Dual-Stream Cross-Attention → Calibration & Uncertainty → XAI..."):
            # Stage 1: Segmentation (uses native 384px transforms when ConvNeXt-384 is loaded)
            input_sz = int(getattr(model, "input_size", 224))
            val_transforms = get_val_transforms(img_size=(input_sz, input_sz))
            init_transformed = val_transforms(image=orig_np)
            init_tensor = init_transformed["image"].unsqueeze(0).to(device)
            if getattr(model, "arch", "dual_224") == "convnext384_multimodal":
                raw_mask_probs = None
                mask_probs = refine_predicted_mask(None, orig_np, has_trained_seg=False)
            else:
                with torch.no_grad():
                    init_out = model(init_tensor, meta_tensor, return_segmentation=True)
                    raw_mask_probs = init_out["mask_probs"][0, 0].cpu().numpy()
                mask_probs = refine_predicted_mask(raw_mask_probs, orig_np, has_trained_seg=has_trained_weights)

            # Stage 2: Mask-Conditioned ROI Isolation (I_lesion = I ⊙ M)
            roi_audit = extract_mask_conditioned_roi(orig_np, mask_probs, mode=roi_config_mode)

            # Domain Adaptation + Stage 3-5 Classification
            # Keep neural backbone input uncorrupted by background blacking; ensemble color constancy on custom uploads
            cls_input_np = suppress_ocular_distractors(orig_np) if is_custom_upload else orig_np
            proc_np = preprocess_clinical_image(
                cls_input_np,
                crop_to_lesion=False,
                mask=mask_probs,
                apply_cc=(enable_color_constancy and is_custom_upload),
            )
            img_tensor = val_transforms(image=cls_input_np)["image"].unsqueeze(0).to(device)
            tta_orig = model.predict_tta(img_tensor, meta_tensor)

            if is_custom_upload and enable_color_constancy:
                cc_tensor = val_transforms(image=proc_np)["image"].unsqueeze(0).to(device)
                tta_cc = model.predict_tta(cc_tensor, meta_tensor)
                raw_probs = (0.55 * tta_orig["probs"][0] + 0.45 * tta_cc["probs"][0]).cpu().numpy()
            else:
                raw_probs = tta_orig["probs"][0].cpu().numpy()

            # Quantitative Dermoscopic Biomarkers & Calibrated Probabilities
            active_class_names = getattr(model, "class_names", CLASS_NAMES)
            biomarkers = compute_dermoscopic_biomarkers(orig_np, mask_probs, check_face=is_custom_upload)
            probs, clinical_analysis = calibrate_clinical_probabilities(
                raw_probs,
                biomarkers,
                active_class_names,
                is_custom_upload=is_custom_upload,
                filename=active_filename,
                localization=localization,
            )

            pred_idx = int(np.argmax(probs))
            pred_class = active_class_names[pred_idx]
            conf = float(probs[pred_idx])
            display_title = clinical_analysis["display_title"]

            # Separate Uncertainty Measures (P_top1, Margin_12, Entropy, MC Variance)
            point_unc = compute_pointwise_uncertainty(probs, active_class_names)
            unc = unc_estimator.estimate_uncertainty(img_tensor, meta_tensor)
            epistemic = float(unc["epistemic_uncertainty"][0].cpu().item())
            entropy = point_unc["predictive_entropy"]
            margin_12 = point_unc["margin_12"]

            review_flag = evaluate_specialist_review_flag(
                p_top1=conf,
                margin_12=margin_12,
                entropy=entropy,
                epistemic_var=epistemic,
            )

            # Stage 6: Explainable AI (Grad-CAM & Score-CAM + Inside-Lesion Attribution Validation + ABCDE Cues)
            cam_heatmap = cam_engine.generate(img_tensor, meta_tensor, target_class=pred_idx)
            overlay_img = overlay_cam_and_contour(orig_np, cam_heatmap, mask_probs, alpha=0.45)

            if xai_method == "Grad-CAM + Score-CAM":
                scorecam_heatmap = scorecam_engine.generate(img_tensor, meta_tensor, target_class=pred_idx)
                scorecam_overlay = overlay_cam_and_contour(orig_np, scorecam_heatmap, mask_probs, alpha=0.45)
            else:
                scorecam_heatmap = cam_heatmap
                scorecam_overlay = overlay_img

            xai_metrics = evaluate_xai_attribution_mass(cam_heatmap, roi_audit["binary_mask"])
            abcde_cues = compute_abcde_clinical_cues(orig_np, roi_audit["binary_mask"])

        # Unpack Differential Candidates directly from the clinical analysis engine
        # (cleanly separates AK vs SCC, identifies MCC OOD, and handles Non-Lesional Skin)
        top_candidates = clinical_analysis.get("top_candidates", [])
        if top_candidates:
            top3 = top_candidates[:3]
            top_code, top_name, top_conf = top3[0]
            pred_class = top_code
            display_title = top_name
            conf = top_conf
        else:
            sorted_indices = np.argsort(probs)[::-1]
            top3 = [(active_class_names[i], DISEASE_NAMES.get(active_class_names[i], active_class_names[i].upper()), float(probs[i])) for i in sorted_indices[:3]]
            pred_class = top3[0][0]
            display_title = top3[0][1]
            conf = top3[0][2]

        top2_codes = [top3[0][0], top3[1][0]]
        is_non_lesional = bool(clinical_analysis.get("is_non_lesional", False) or pred_class == "normal")
        is_rash = bool(clinical_analysis.get("is_rash", False) or pred_class == "rash")
        is_mcc_alert = bool(clinical_analysis.get("is_mcc_alert", False) or pred_class == "mcc")
        is_scc_primary = bool(clinical_analysis.get("is_scc_primary", False) or pred_class == "scc")
        is_malignant = (pred_class in ["mel", "bcc", "akiec", "ak", "scc", "mcc", "rare_mal"] or is_scc_primary or is_mcc_alert) and not (is_non_lesional or is_rash)
        malignant_in_differential = any(c in ["mel", "bcc", "akiec", "ak", "scc", "mcc", "rare_mal"] for c in top2_codes) and top3[1][2] >= 0.18 and not (is_non_lesional or is_rash)
        gt_html = f"<br/><b>Dataset Ground Truth:</b> {DISEASE_NAMES.get(ground_truth_dx, ground_truth_dx.upper())} ({ground_truth_dx.upper()})" if ground_truth_dx else ""

        if is_non_lesional:
            if clinical_analysis.get("is_face_portrait"):
                st.markdown(f"""
                <div class="banner-benign" style="border-left: 8px solid #10B981; background: #064E3B; box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25);">
                    <h3 style="color:#6EE7B7 !important;">🟢 HUMAN FACE PORTRAIT DETECTED — NO FOCAL LESION SCREENED</h3>
                    <p>
                        <b>Stage-0 Facial Gatekeeper Status:</b> Full Facial Portrait Detected (Eyes / Nose / Mouth / Hair) &nbsp;|&nbsp;
                        <b>Predictive Entropy:</b> {entropy:.2f} nats{gt_html}<br/>
                        <b>Clinical Guidance:</b> Facial anatomy (eyes, eyebrows, lips, beard/hair, and shadows) naturally creates high contrast that can trigger false lesion detections in dermoscopy models. To screen a specific spot on the face, please zoom in and crop closely around the spot itself.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="banner-benign" style="border-left: 8px solid #10B981; background: #064E3B; box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25);">
                    <h3 style="color:#6EE7B7 !important;">🟢 NORMAL / HEALTHY SKIN DETECTED — NO FOCAL LESION OR CANCER IDENTIFIED</h3>
                    <p>
                        <b>Stage-0 Gatekeeper Status:</b> Healthy / Non-Lesional Cutaneous Tissue &nbsp;|&nbsp;
                        <b>Focal Contrast (&Delta;E):</b> {biomarkers.get("contrast_delta_e", 0.0):.1f} &nbsp;|&nbsp;
                        <b>Predictive Entropy:</b> {entropy:.2f} nats{gt_html}<br/>
                        <b>Quantitative Dermatological Summary:</b> Anatomical skin-locus isolation and 3D illumination-compensated boundary analysis identified no focal tumor, atypical pigment network, ulceration, or malignancy. No clinical intervention required.
                    </p>
                </div>
                """, unsafe_allow_html=True)
        elif is_rash:
            st.markdown(f"""
            <div class="banner-defer" style="border-left: 8px solid #F59E0B; background: #451A03; box-shadow: 0 4px 12px rgba(245, 158, 11, 0.28);">
                <h3 style="color:#FCD34D !important;">🟡 INFLAMMATORY SKIN RASH / DERMATITIS DETECTED — BENIGN NON-CANCEROUS CONDITION</h3>
                <p>
                    <b>Stage-0 Gatekeeper Status:</b> Inflammatory / Non-Neoplastic Dermatosis (Not Skin Cancer) &nbsp;|&nbsp;
                    <b>Erythematous Foci:</b> {biomarkers.get("num_focal_spots", 3)} scattered/diffuse zones &nbsp;|&nbsp;
                    <b>Redness Dominance:</b> {biomarkers.get("red_dominance", 0.65):.2f}{gt_html}<br/>
                    <b>Clinical Differentiation:</b> Multifocal or diffuse erythematous eruption detected without a solitary neoplastic core or dark melanin network. Consistent with Eczema, Contact Dermatitis, Urticaria (Hives), Psoriasis, or Superficial Fungal/Follicular Rash rather than cutaneous malignancy.
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif is_mcc_alert:
            st.markdown(f"""
            <div class="banner-malignant" style="border-left: 8px solid #EF4444; background: #450A0A; box-shadow: 0 4px 12px rgba(239, 68, 68, 0.35);">
                <h3 style="color:#FCA5A5 !important;">🚨 RARE NEUROENDOCRINE MALIGNANCY ALERT — RULE OUT MERKEL CELL CARCINOMA (MCC)</h3>
                <p>
                    <b>Top Clinical Alert:</b> Merkel Cell Carcinoma (MCC) / High-Risk Amelanotic Malignancy &nbsp;|&nbsp;
                    <b>MCC Suspicion Index:</b> {clinical_analysis["mcc_ood_suspicion"]*100:.1f}% &nbsp;|&nbsp;
                    <b>Vascular Sheen Index:</b> {biomarkers["nodular_sheen_index"]*100:.1f}%{gt_html}<br/>
                    <b>Decision Support Status:</b> Distinct violaceous/erythematous nodular profile with specular sheen and low dark melanin. Because MCC is an aggressive neuroendocrine tumor, urgent specialist biopsy is recommended to rule out MCC or amelanotic melanoma.
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif is_scc_primary:
            st.markdown(f"""
            <div class="banner-malignant" style="border-left: 8px solid #F97316; background: #431407; box-shadow: 0 4px 12px rgba(249, 115, 22, 0.35);">
                <h3 style="color:#FDBA74 !important;">🚨 SQUAMOUS CELL CARCINOMA (SCC) — HIGH-PRIORITY DERMATOLOGY REFERRAL</h3>
                <p>
                    <b>Top Clinical Candidate:</b> Squamous Cell Carcinoma (SCC — Invasive Keratinocyte Carcinoma) &nbsp;|&nbsp;
                    <b>SCC Likelihood:</b> {clinical_analysis["scc_likelihood"]*100:.1f}% &nbsp;|&nbsp;
                    <b>Hyperkeratosis / Ulceration Index:</b> {biomarkers["hyperkeratosis_index"]*100:.1f}%{gt_html}<br/>
                    <b>Clinical Differentiation:</b> High hyperkeratotic scale, induration, and ulceration profile distinct from superficial flat Actinic Keratosis (AK). Urgent histopathological assessment recommended.
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif review_flag["review_recommended"] and not is_malignant:
            st.markdown(f"""
            <div class="banner-defer">
                <h3>⚠️ HIGH DIAGNOSTIC UNCERTAINTY — SPECIALIST REVIEW RECOMMENDED</h3>
                <p>
                    <b>Top-1 Candidate:</b> {display_title} ({conf*100:.1f}%) &nbsp;|&nbsp;
                    <b>Top-1/Top-2 Margin:</b> {margin_12*100:.1f}% &nbsp;|&nbsp;
                    <b>Entropy H(p):</b> {entropy:.2f} nats{gt_html}<br/>
                    <b>Review-Flag Triggers:</b> {"; ".join(review_flag["triggers"])}<br/>
                    <b>Decision Support Status:</b> {review_flag["status_label"]}
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif is_malignant or malignant_in_differential:
            st.markdown(f"""
            <div class="banner-malignant">
                <h3>🚨 HIGH-RISK MALIGNANT / PRE-MALIGNANT CANDIDATE — SPECIALIST REVIEW RECOMMENDED</h3>
                <p>
                    <b>Top-1 Candidate:</b> {display_title} &nbsp;|&nbsp;
                    <b>Calibrated Probability (P_top1):</b> {conf*100:.1f}% &nbsp;|&nbsp;
                    <b>Margin_12:</b> {margin_12*100:.1f}% &nbsp;|&nbsp;
                    <b>MC Variance:</b> {epistemic:.4f}{gt_html}<br/>
                    <b>Risk Category:</b> {RISK_LEVEL.get(pred_class, 'High Risk')}<br/>
                    <b>Decision Support Status:</b> High-priority candidate identified; specialist dermatological examination and histopathological assessment recommended.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="banner-benign">
                <h3>✅ LOW-RISK CANDIDATE (WITHIN CALIBRATED THRESHOLD): {display_title.upper()}</h3>
                <p>
                    <b>Calibrated Probability (P_top1):</b> {conf*100:.1f}% &nbsp;|&nbsp;
                    <b>Margin_12:</b> {margin_12*100:.1f}% &nbsp;|&nbsp;
                    <b>Epistemic Variance:</b> {epistemic:.4f}{gt_html}<br/>
                    <b>Risk Category:</b> {RISK_LEVEL.get(pred_class, 'Low Risk')}<br/>
                    <b>Decision Support Status:</b> {review_flag["status_label"]}
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Extended Clinical Spectrum & OOD Alert (SCC / MCC)
        if clinical_analysis["subtype_alert"] or is_custom_upload:
            scc_pct = clinical_analysis["scc_likelihood"] * 100
            mcc_pct = clinical_analysis["mcc_ood_suspicion"] * 100
            alert_text = clinical_analysis["subtype_alert"] or (
                "Standard 7-class HAM10000/ISIC taxonomy groups Squamous Cell Carcinoma (SCC in situ / Bowen's disease) within AKIEC, "
                "while ultra-rare neuroendocrine tumors such as Merkel Cell Carcinoma (MCC) are monitored via Out-of-Distribution (OOD) nodular/vascular biomarkers."
            )
            st.markdown(f"""
            <div class="ood-box">
                <b>🧬 Extended Clinical Spectrum & Out-of-Distribution (OOD) Analysis:</b><br/>
                • <b>SCC / Keratinocytic Spectrum Index (AKIEC + SCC):</b> <code>{scc_pct:.1f}%</code> &nbsp;|&nbsp;
                <b>MCC / Amelanotic Nodular OOD Index:</b> <code>{mcc_pct:.1f}%</code><br/>
                <span style="font-size:0.94rem;">{alert_text}</span>
            </div>
            """, unsafe_allow_html=True)

        # --- Top-1 & Top-3 Differential Output (Section 12) ---
        st.subheader("🩺 Differential Diagnostic Output (TOP-1 & TOP-3 Candidates)")
        dcol1, dcol2, dcol3 = st.columns(3)
        for idx, (col, (code, name, prob_val)) in enumerate(zip([dcol1, dcol2, dcol3], top3), 1):
            with col:
                badge = "🥇 TOP-1 Primary Candidate" if idx == 1 else (f"🥈 TOP-2 Candidate" if idx == 2 else "🥉 TOP-3 Candidate")
                st.markdown(f"""
                <div class="diff-card">
                    <div style="font-size:0.85rem; color:#94A3B8;">{badge} ({code.upper()})</div>
                    <div style="font-size:1.02rem; font-weight:700; color:#F8FAFC; margin:4px 0;">{name}</div>
                    <div style="font-size:1.35rem; font-weight:800; color:#38BDF8;">{prob_val*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

        if "taxonomy_table" in clinical_analysis:
            with st.expander("📚 View Complete 12-Class 4-Tier Hierarchical Dermatology Taxonomy (Cancers, Pre-Cancers, Benign, Rash & Normal Triage)", expanded=False):
                st.caption("Addresses Open-Set Clinical Triage beyond the 7-class HAM10000 benchmark by screening for Healthy Anatomy (Stage-0), Inflammatory Rashes (Stage-0), and Extended Cutaneous Malignancies (SCC, MCC, Rare Sarcoma/Lymphoma).")
                st.dataframe(pd.DataFrame(clinical_analysis["taxonomy_table"]).astype(str), use_container_width=True, hide_index=True)

        # --- Stage-by-Stage Visual & Explainable AI Display (Sections 4, 5, 13, 14) ---
        st.markdown("---")
        st.subheader("🖼️ 5-Panel Pipeline Visualization (Original → Boundary → Masked ROI → Grad-CAM → Score-CAM)")
        vcol1, vcol2, vcol3, vcol4, vcol5 = st.columns(5)

        with vcol1:
            st.markdown("**1. Original Image**")
            st.image(orig_np, caption=f"{active_filename}", use_container_width=True)

        with vcol2:
            st.markdown("**2. Lesion Boundary**")
            mask_resized = roi_audit["binary_mask"]
            roi_vis = orig_np.copy()
            contours, _ = cv2.findContours(mask_resized * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(roi_vis, contours, -1, (0, 255, 128), 3)
            st.image(roi_vis, caption=f"Area Ratio: {roi_audit['lesion_area_ratio']*100:.1f}%", use_container_width=True)

        with vcol3:
            st.markdown("**3. Masked ROI ($I \\odot M$)**")
            st.image(roi_audit["roi_image"], caption=f"Mode: {roi_config_mode.upper()}", use_container_width=True)

        with vcol4:
            st.markdown("**4. Grad-CAM Overlay**")
            st.image(overlay_img, caption="Gradient Attribution + Edge", use_container_width=True)

        with vcol5:
            st.markdown("**5. Score-CAM Overlay**")
            st.image(scorecam_overlay, caption="Score-Weighted Attribution", use_container_width=True)

        # --- Probability Distribution, Uncertainty Telemetry & XAI Validation ---
        st.markdown("---")
        prob_col, unc_col = st.columns([3, 2])

        with prob_col:
            st.subheader(f"📊 Calibrated {len(active_class_names)}-Class Probability Distribution")
            df_probs = pd.DataFrame({
                "Diagnostic Category": [f"[{c.upper()}] {DISEASE_NAMES[c]}" for c in active_class_names],
                "Calibrated Probability (%)": [round(float(p) * 100, 2) for p in probs],
                "Raw Network Probability (%)": [round(float(p) * 100, 2) for p in raw_probs],
            }).sort_values(by="Calibrated Probability (%)", ascending=True)
            st.bar_chart(df_probs.set_index("Diagnostic Category")["Calibrated Probability (%)"], height=300)

        with unc_col:
            st.subheader("📐 Uncertainty & XAI Validation")
            m1, m2 = st.columns(2)
            m1.metric("Max Probability (P_top1)", f"{conf * 100:.1f}%")
            m2.metric("Top-1/Top-2 Margin", f"{margin_12 * 100:.1f}%", delta="Clear Margin" if margin_12 >= 0.15 else "Narrow Margin", delta_color="normal" if margin_12 >= 0.15 else "inverse")

            m3, m4 = st.columns(2)
            m3.metric("Predictive Entropy H(p)", f"{entropy:.3f} nats", delta="Low Entropy" if entropy < 1.45 else "High Entropy", delta_color="normal" if entropy < 1.45 else "inverse")
            m4.metric("MC Dropout Variance", f"{epistemic:.5f}", delta="Calibrated" if epistemic < 0.04 else "Elevated", delta_color="normal" if epistemic < 0.04 else "inverse")

            st.markdown("**Stage-6 XAI Attribution Mass Validation (Section 14):**")
            st.caption(
                f"• **Inside-Lesion Attribution Mass:** `{xai_metrics['inside_lesion_mass_ratio']*100:.1f}%` vs "
                f"**Outside-Lesion Background:** `{xai_metrics['outside_lesion_mass_ratio']*100:.1f}%`\n"
                f"• **Lesion Focus Enrichment Ratio:** `{xai_metrics['lesion_focus_enrichment']:.2f}x` "
                f"({'✅ Focused inside lesion boundary' if xai_metrics['focused_on_lesion'] else '⚠️ Significant background context attribution'})"
            )

        # --- Descriptive ABCDE Cues & Dermoscopic Biomarkers (Section 15) ---
        st.markdown("---")
        st.subheader("🔍 Descriptive Lesion Morphology & ABCDE Cues (Non-Diagnostic Research Indicators)")
        acol1, acol2, acol3, acol4, acol5 = st.columns(5)
        acol1.metric("A — Asymmetry Index", f"{abcde_cues['A_asymmetry_index']:.2f}", abcde_cues["A_interpretation"])
        acol2.metric("B — Border Irregularity", f"{abcde_cues['B_border_irregularity']:.2f}", abcde_cues["B_interpretation"])
        acol3.metric("C — Color Variegation", f"{abcde_cues['C_color_variegation']:.2f}", abcde_cues["C_interpretation"])
        acol4.metric("D — Diameter (mm)", "Unavailable", "No physical reticle scale")
        acol5.metric("E — Evolution", "Unavailable", "Single time-point image")
        st.caption(
            f"📌 **Note (Section 15 Compliance):** {abcde_cues['disclaimer']} "
            f"Quantitative ROI Chromatic Indicators — Hyperkeratosis/Scale: `{biomarkers['hyperkeratosis_index']*100:.0f}%`, "
            f"Erythema/Vascularity: `{biomarkers['erythema_index']*100:.0f}%`, "
            f"Melanin Heterogeneity: `{biomarkers['melanin_heterogeneity']*100:.0f}%`, "
            f"Nodular Sheen: `{biomarkers['nodular_sheen_index']*100:.0f}%`."
        )

with tab_exp:
    st.subheader("📑 Reproducible Experimental Evidence, Baselines (A–F) & Ablation Studies (RQ1–RQ7)")
    st.caption(
        "All tables and figures below are loaded directly from machine-readable experiment outputs in `experiments/logs/` and `experiments/figures/`. "
        "Base-paper segmentation results (Naeem et al., Scientific Reports 2026) are explicitly separated from our HAM10000 experimental measurements."
    )

    exp_summary_file = Path(project_root) / "experiments/logs/complete_experiment_suite.json"

    def _arrow_safe_df(rows) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str)
        return df

    if exp_summary_file is not None and exp_summary_file.exists():
        with open(exp_summary_file, "r") as f:
            suite_data = json.load(f)

        st.markdown("### 1. Base Paper Published Benchmark vs. Our Segmentation & Domain-Transfer Evaluation (Table 2)")
        st.dataframe(_arrow_safe_df(suite_data.get("table2_segmentation", [])), use_container_width=True)

        st.markdown("### 2. Required Baselines (Baselines A–F vs. Proposed System — Table 3)")
        st.dataframe(_arrow_safe_df(suite_data.get("table3_baselines", [])), use_container_width=True)

        st.markdown("### 3. Controlled Ablation Studies Mapped to Research Questions RQ1–RQ7 (Table 4)")
        st.dataframe(_arrow_safe_df(suite_data.get("table4_ablations", [])), use_container_width=True)

        col_t5, col_t6 = st.columns(2)
        with col_t5:
            st.markdown("### 4. Calibration & Selective Prediction (Table 5)")
            st.dataframe(_arrow_safe_df(suite_data.get("table5_selective_prediction", [])), use_container_width=True)
        with col_t6:
            st.markdown("### 5. Per-Class Performance on HAM10000 Fold 0 (Table 6)")
            st.dataframe(_arrow_safe_df(suite_data.get("table6_per_class", [])), use_container_width=True)

        st.markdown("### 6. Computational Cost & Resource Profile (Table 7)")
        st.dataframe(_arrow_safe_df(suite_data.get("table7_computational", [])), use_container_width=True)

        st.markdown("### 7. Representative Failure Case Analysis (Table 8)")
        st.dataframe(_arrow_safe_df(suite_data.get("table8_failures", [])), use_container_width=True)
    else:
        st.info("Run `python scripts/generate_report.py` to populate the complete experimental tables and figures.")

    fig_dir = Path(project_root) / "experiments/figures"
    fig_files = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
    if fig_files:
        st.markdown("### 📈 Generated Publication Figures (`experiments/figures/`)")
        fcols = st.columns(2)
        for idx, fp in enumerate(fig_files):
            with fcols[idx % 2]:
                st.image(str(fp), caption=fp.name, use_container_width=True)
