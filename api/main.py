"""
Clinical Decision Support System (CDSS) REST API — Skin Cancer Diagnostic Service
FastAPI backend implementing all required research decision-support endpoints (Section 30):
- GET  /health
- POST /segment
- POST /predict
- POST /explain
- POST /review
"""

import base64
import io
import json
import sys
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from PIL import Image
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.data.ham10000_dataset import CLASS_NAMES
from src.uncertainty.clinical_differential import EXTENDED_CLINICAL_NAMES
from api.inference_service import CDSSInferenceService, encode_rgb_to_base64
from api.case_store import CaseStore

SERVICE = CDSSInferenceService(project_root=project_root)
CASE_STORE = CaseStore(project_root / "experiments/cdss_cases.db")

HAM7_CKPT_FILES = (
    "experiments/checkpoints/best_convnext384_ham7_v27.pt",
    "experiments/checkpoints/best_swin384_ham7_v27.pt",
    "experiments/checkpoints/best_convnext_base384_ham7_v29.pt",
)


def _ham7_available() -> bool:
    return all((project_root / rel).exists() for rel in HAM7_CKPT_FILES)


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


@app.get("/")
def root_info() -> Dict[str, Any]:
    return {
        "service": "DermaCDSS Clinical Decision Support API",
        "status": "online",
        "health_endpoint": "/health",
        "interactive_docs": "/docs",
        "frontend_portal": "http://localhost:5173",
    }


@app.get("/health")
def health_check() -> Dict[str, Any]:
    SERVICE.ensure_loaded()
    return {
        "status": "healthy",
        "device": str(SERVICE.device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "trained_checkpoint_loaded": SERVICE.has_trained_ckpt,
        "model_mode": getattr(SERVICE, "_loaded_mode", "clinical_9"),
        "ham7_available": _ham7_available(),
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


# ---------------------------------------------------------------------------
# 2-Way Patient & Doctor Dashboard Endpoints
# ---------------------------------------------------------------------------

HIGH_RISK_CODES = {"mel", "bcc", "scc", "mcc", "rare_mal"}
MODERATE_RISK_CODES = {"ak", "akiec"}


class SignupPayload(BaseModel):
    full_name: str
    email: str
    password: str
    phone: str = ""


class LoginPayload(BaseModel):
    email: str
    password: str
    role: Optional[str] = None


def _get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")
    token = authorization.split(" ", 1)[1].strip()
    user = CASE_STORE.get_user_by_token(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    return user


def _require_doctor(user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
    if user["role"] != "doctor":
        raise HTTPException(status_code=403, detail="Dermatology department access required.")
    return user


@app.post("/auth/signup")
def auth_signup(body: SignupPayload) -> Dict[str, Any]:
    if len(body.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if not body.full_name.strip() or "@" not in body.email:
        raise HTTPException(status_code=400, detail="Valid full name and email are required.")
    try:
        session = CASE_STORE.register_patient(
            full_name=body.full_name,
            email=body.email,
            password=body.password,
            phone=body.phone,
        )
        return session
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/auth/login")
def auth_login(body: LoginPayload) -> Dict[str, Any]:
    session = CASE_STORE.login(
        email=body.email,
        password=body.password,
        required_role=body.role,
    )
    if session is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return session


@app.get("/auth/me")
def auth_me(user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
    return {"user": user}


@app.post("/auth/logout")
def auth_logout(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    if authorization and authorization.lower().startswith("bearer "):
        CASE_STORE.logout(authorization.split(" ", 1)[1].strip())
    return {"ok": True}


class DoctorReviewPayload(BaseModel):
    doctor_name: str = "Dr. Attending Dermatologist"
    doctor_diagnosis_code: str
    doctor_diagnosis_name: str
    doctor_action: str
    doctor_notes: str = ""


class ReanalyzePayload(BaseModel):
    model_mode: str = "clinical_9"


def _build_case_ai_payload(orig_np: np.ndarray, age: float, sex: str, localization: str, model_mode: str, filename: str = "") -> Dict[str, Any]:
    if model_mode == "ham7_v29" and not _ham7_available():
        raise HTTPException(status_code=400, detail="HAM10000 7-class v2.9 checkpoints are not available on this server.")
    res = SERVICE.run_full_pipeline(
        orig_np,
        age=age,
        sex=sex,
        localization=localization,
        is_custom_upload=True,
        enable_color_constancy=False,
        enable_roi_crop=True,
        compute_score_cam=False,
        filename=filename,
        model_mode=model_mode,
    )
    cal_probs = res["calibrated_probs"]
    pu = res["point_uncertainty"]
    rf = res["review_flag"]
    seg = res["segmentation"]
    active_classes = getattr(SERVICE, "class_names", list(CLASS_NAMES))

    top3 = [
        {
            "rank": item["rank"],
            "class_code": item["class_code"],
            "class_name": EXTENDED_CLINICAL_NAMES.get(item["class_code"], item["class_code"].upper()),
            "probability": round(float(item["probability"]), 4),
        }
        for item in pu["top3"]
    ]
    top1 = top3[0]
    code = top1["class_code"]
    if code in HIGH_RISK_CODES:
        risk_tier = "high"
    elif code in MODERATE_RISK_CODES or rf["review_recommended"]:
        risk_tier = "moderate"
    else:
        risk_tier = "low"

    return {
        "model_mode": model_mode,
        "top1_class": code,
        "top1_name": top1["class_name"],
        "top1_prob": top1["probability"],
        "risk_tier": risk_tier,
        "review_recommended": bool(rf["review_recommended"]),
        "top3": top3,
        "probabilities": {c: round(float(cal_probs[i]), 4) for i, c in enumerate(active_classes)},
        "uncertainty": {
            "p_top1": round(float(pu["p_top1"]), 4),
            "margin_12": round(float(pu["margin_12"]), 4),
            "predictive_entropy": round(float(pu["predictive_entropy"]), 4),
            "epistemic_variance": round(float(res["epistemic_variance"]), 5),
        },
        "review_flag": rf,
        "abcde_cues": res["abcde_cues"],
        "original_image_b64": encode_rgb_to_base64(orig_np, ext=".jpg"),
        "roi_image_b64": encode_rgb_to_base64(seg["cropped_roi_image"], ext=".jpg"),
        "gradcam_overlay_b64": encode_rgb_to_base64(res["gradcam_overlay"], ext=".jpg"),
        "segmentation_mask_b64": encode_rgb_to_base64(seg["segmentation_mask"] * 255, ext=".png"),
    }


@app.get("/cases")
def list_cases_endpoint(user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
    patient_filter = user["id"] if user["role"] == "patient" else None
    cases = CASE_STORE.list_cases(patient_user_id=patient_filter)
    pending = sum(1 for c in cases if c["status"] == "pending")
    urgent = sum(1 for c in cases if c["status"] == "pending" and c["risk_tier"] == "high")
    reviewed = sum(1 for c in cases if c["status"] == "reviewed")
    return {
        "summary": {
            "total": len(cases),
            "pending": pending,
            "urgent": urgent,
            "reviewed": reviewed,
        },
        "cases": cases,
    }


@app.post("/cases")
def create_case_endpoint(
    image: UploadFile = File(...),
    patient_name: str = Form(""),
    age: int = Form(55),
    sex: str = Form("unknown"),
    localization: str = Form("unknown"),
    duration: str = Form(""),
    symptoms: str = Form("[]"),
    patient_notes: str = Form(""),
    model_mode: str = Form("clinical_9"),
    user: Dict[str, Any] = Depends(_get_current_user),
) -> Dict[str, Any]:
    orig_np = _read_validated_image(image)
    try:
        parsed_symptoms: List[str] = json.loads(symptoms) if symptoms else []
    except Exception:
        parsed_symptoms = [s.strip() for s in symptoms.split(",") if s.strip()]

    ai_payload = _build_case_ai_payload(
        orig_np,
        age=float(age),
        sex=sex,
        localization=localization,
        model_mode=model_mode,
        filename=image.filename or "",
    )
    resolved_name = patient_name.strip() or user["full_name"]
    case_payload = {
        "patient_user_id": user["id"] if user["role"] == "patient" else None,
        "patient_name": resolved_name,
        "age": int(age),
        "sex": sex,
        "localization": localization,
        "duration": duration.strip(),
        "symptoms": parsed_symptoms,
        "patient_notes": patient_notes.strip(),
        **ai_payload,
    }
    created = CASE_STORE.create_case(case_payload)
    return {"case": created}


@app.get("/cases/{case_id}")
def get_case_endpoint(case_id: int, user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
    case = CASE_STORE.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if user["role"] == "patient" and case.get("patient_user_id") != user["id"]:
        raise HTTPException(status_code=403, detail="Access denied.")
    return {"case": case}


@app.post("/cases/{case_id}/reanalyze")
def reanalyze_case_endpoint(
    case_id: int,
    body: ReanalyzePayload,
    _doc: Dict[str, Any] = Depends(_require_doctor),
) -> Dict[str, Any]:
    case = CASE_STORE.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    img_bytes = base64.b64decode(case["original_image_b64"])
    orig_np = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    ai_payload = _build_case_ai_payload(
        orig_np,
        age=float(case["age"]),
        sex=case["sex"],
        localization=case["localization"],
        model_mode=body.model_mode,
    )
    updated = CASE_STORE.update_ai_analysis(case_id, ai_payload)
    return {"case": updated}


@app.patch("/cases/{case_id}/review")
def review_case_endpoint(
    case_id: int,
    body: DoctorReviewPayload,
    doc: Dict[str, Any] = Depends(_require_doctor),
) -> Dict[str, Any]:
    case = CASE_STORE.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    updated = CASE_STORE.submit_doctor_review(
        case_id=case_id,
        doctor_name=body.doctor_name.strip() or doc["full_name"],
        doctor_diagnosis_code=body.doctor_diagnosis_code.strip(),
        doctor_diagnosis_name=body.doctor_diagnosis_name.strip(),
        doctor_action=body.doctor_action.strip(),
        doctor_notes=body.doctor_notes.strip(),
    )
    return {"case": updated}


@app.delete("/cases/{case_id}")
def delete_case_endpoint(case_id: int, user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
    case = CASE_STORE.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if user["role"] == "patient" and case.get("patient_user_id") != user["id"]:
        raise HTTPException(status_code=403, detail="Access denied.")
    deleted = CASE_STORE.delete_case(case_id)
    return {"deleted": deleted, "case_id": case_id}
