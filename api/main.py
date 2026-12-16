"""
Clinical Decision Support System (CDSS) REST API — Skin Cancer Diagnostic Service
FastAPI backend implementing all required research decision-support endpoints (Section 30):
- GET  /health
- POST /segment
- POST /predict
- POST /explain
- POST /review
"""

import io
import sys
from contextlib import asynccontextmanager
from typing import Dict, Any
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from PIL import Image
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.data.ham10000_dataset import CLASS_NAMES
from src.uncertainty.clinical_differential import EXTENDED_CLINICAL_NAMES
from api.inference_service import CDSSInferenceService, encode_rgb_to_base64

SERVICE = CDSSInferenceService(project_root=project_root)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    SERVICE.ensure_loaded()
    yield


app = FastAPI(
    title="Skin Cancer CDSS Research Prototype API",
    description=(
        "Research-Grade Multimodal Skin Cancer Clinical Decision Support System "
        "(Swin-UMamba + ConvNeXt + Swin Transformer + Cross-Attention + Uncertainty + XAI). "
        "Not for unsupervised clinical diagnosis."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _read_validated_image(image: UploadFile) -> np.ndarray:
    if image.content_type and not any(t in image.content_type.lower() for t in ["jpeg", "jpg", "png", "webp", "bmp", "octet-stream"]):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {image.content_type}")
    try:
        image.file.seek(0)
        contents = image.file.read()
        if not contents:
            raise ValueError("Uploaded file is empty.")
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        arr = np.array(pil_img)
        if arr.ndim != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
            raise ValueError("Image resolution too small or invalid dimensions.")
        return arr
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupt image file: {str(e)}")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    SERVICE.ensure_loaded()
    return {
        "status": "healthy",
        "device": str(SERVICE.device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "trained_checkpoint_loaded": SERVICE.has_trained_ckpt,
        "classes": getattr(SERVICE, "class_names", CLASS_NAMES),
        "disclaimer": "Research Decision Support Prototype — Not for Unsupervised Diagnostic Use.",
    }


@app.post("/segment")
def segment_endpoint(
    image: UploadFile = File(...),
) -> Dict[str, Any]:
    """
    Stage 1 & 2 Endpoint:
    Returns lesion segmentation mask, boundary edge visualization, masked ROI, and segmentation metadata.
    """
    orig_np = _read_validated_image(image)
    res = SERVICE.run_full_pipeline(orig_np, compute_score_cam=False)
    seg = res["segmentation"]

    return {
        "mask_b64": encode_rgb_to_base64(seg["segmentation_mask"] * 255, ext=".png"),
        "boundary_b64": encode_rgb_to_base64(seg["lesion_boundary_map"], ext=".png"),
        "overlay_b64": encode_rgb_to_base64(seg["overlay_visualization"], ext=".jpg"),
        "masked_roi_b64": encode_rgb_to_base64(seg["cropped_roi_image"], ext=".jpg"),
        "segmentation_metadata": {
            "lesion_area_ratio": seg["lesion_area_ratio"],
            "bbox": list(seg["bbox"]),
            "fallback_used": seg["fallback_used"],
        },
        "disclaimer": "Research Decision Support Prototype — Not for Unsupervised Diagnostic Use.",
    }


@app.post("/predict")
def predict_endpoint(
    image: UploadFile = File(...),
    age: float = Form(55.0),
    sex: str = Form("unknown"),
    localization: str = Form("unknown"),
) -> Dict[str, Any]:
    """
    Stage 3–5 Endpoint:
    Returns TOP-1, TOP-3 differential candidates, raw & calibrated probability distributions,
    uncertainty measures (P_top1, Margin_12, Entropy, MC Variance), and specialist review flag.
    """
    orig_np = _read_validated_image(image)
    res = SERVICE.run_full_pipeline(
        orig_np,
        age=age,
        sex=sex,
        localization=localization,
        compute_score_cam=False,
        filename=image.filename or "",
    )

    cal_probs = res["calibrated_probs"]
    raw_probs = res["raw_probs"]
    pu = res["point_uncertainty"]
    rf = res["review_flag"]
    seg = res["segmentation"]

    candidates = res["clinical_analysis"].get("top_candidates", [])
    if candidates:
        top3_formatted = [
            {
                "rank": idx,
                "class_code": code,
                "class_name": name,
                "probability": round(prob, 4),
            }
            for idx, (code, name, prob) in enumerate(candidates[:3], 1)
        ]
        top1_cand = top3_formatted[0]
        pred_code = top1_cand["class_code"]
        pred_desc = top1_cand["class_name"]
        pred_conf = top1_cand["probability"]
    else:
        pred_code = pu["top1"]["class_code"]
        pred_desc = res["clinical_analysis"]["display_title"]
        pred_conf = pu["p_top1"]
        top3_formatted = [
            {
                "rank": item["rank"],
                "class_code": item["class_code"],
                "class_name": EXTENDED_CLINICAL_NAMES.get(item["class_code"], item["class_code"].upper()),
                "probability": item["probability"],
            }
            for item in pu["top3"]
        ]
        top1_cand = top3_formatted[0]

    return {
        "prediction": {
            "class": pred_code,
            "description": pred_desc,
            "confidence": pred_conf,
            "is_malignant": pred_code in ["mel", "bcc", "akiec", "ak", "scc", "mcc", "rare_mal"],
        },
        "top1": top1_cand,
        "top3": top3_formatted,
        "probabilities": {
            c: round(float(cal_probs[i]), 4)
            for i, c in enumerate(getattr(SERVICE, "class_names", CLASS_NAMES))
        },
        "raw_probabilities": {
            c: round(float(raw_probs[i]), 4)
            for i, c in enumerate(getattr(SERVICE, "class_names", CLASS_NAMES))
        },
        "uncertainty": {
            "p_top1": pu["p_top1"],
            "margin_12": pu["margin_12"],
            "predictive_entropy": pu["predictive_entropy"],
            "epistemic": round(res["epistemic_variance"], 5),
            "aleatoric_entropy": pu["predictive_entropy"],
            "confidence": pu["p_top1"],
        },
        "clinical_decision_support": {
            "refer_to_specialist": rf["review_recommended"] or pred_code in ["mel", "bcc", "akiec", "ak", "scc", "mcc", "rare_mal"],
            "status_label": rf["status_label"],
            "clinical_justification": "; ".join(rf["triggers"]),
            "recommended_action": (
                "High-Risk Malignant / Pre-Malignant Candidate or High Diagnostic Uncertainty — Specialist Review Recommended."
                if rf["review_recommended"] or pred_code in ["mel", "bcc", "akiec", "ak", "scc", "mcc", "rare_mal"]
                else "Within Calibrated Research Confidence Threshold — Routine Specialist Verification Advised."
            ),
        },
        "extended_clinical_analysis": res["clinical_analysis"],
        "visualizations": {
            "gradcam_overlay_b64": encode_rgb_to_base64(res["gradcam_overlay"], ext=".jpg"),
            "segmentation_mask_b64": encode_rgb_to_base64(seg["segmentation_mask"] * 255, ext=".png"),
        },
        "disclaimer": "Research Decision Support Prototype — Not for Unsupervised Diagnostic Use.",
    }


@app.post("/explain")
def explain_endpoint(
    image: UploadFile = File(...),
    age: float = Form(55.0),
    sex: str = Form("unknown"),
    localization: str = Form("unknown"),
) -> Dict[str, Any]:
    """
    Stage 6 Endpoint:
    Returns Score-CAM, Grad-CAM, combined boundary overlay, inside-vs-outside lesion attribution mass ratio,
    and descriptive ABCDE cues.
    """
    orig_np = _read_validated_image(image)
    res = SERVICE.run_full_pipeline(orig_np, age=age, sex=sex, localization=localization, compute_score_cam=True)

    return {
        "gradcam_overlay_b64": encode_rgb_to_base64(res["gradcam_overlay"], ext=".jpg"),
        "scorecam_overlay_b64": encode_rgb_to_base64(res["scorecam_overlay"], ext=".jpg"),
        "attribution_validation": res["xai_validation"],
        "abcde_cues": res["abcde_cues"],
        "disclaimer": "XAI heatmaps indicate spatial model attribution and do not prove clinical reasoning.",
    }


@app.post("/review")
def review_endpoint(
    image: UploadFile = File(...),
    age: float = Form(55.0),
    sex: str = Form("unknown"),
    localization: str = Form("unknown"),
) -> Dict[str, Any]:
    """
    Selective Prediction & Review-Flag Endpoint:
    Evaluates calibrated confidence, Top-1/Top-2 margin, entropy, and MC variance against
    validation-selected research thresholds.
    """
    orig_np = _read_validated_image(image)
    res = SERVICE.run_full_pipeline(
        orig_np,
        age=age,
        sex=sex,
        localization=localization,
        compute_score_cam=False,
        filename=image.filename or "",
    )
    pu = res["point_uncertainty"]
    rf = res["review_flag"]

    return {
        "p_top1_confidence": pu["p_top1"],
        "margin_12": pu["margin_12"],
        "predictive_entropy": pu["predictive_entropy"],
        "epistemic_variance": round(res["epistemic_variance"], 5),
        "review_recommended": rf["review_recommended"],
        "status_label": rf["status_label"],
        "triggers": rf["triggers"],
        "disclaimer": rf["disclaimer"],
    }
