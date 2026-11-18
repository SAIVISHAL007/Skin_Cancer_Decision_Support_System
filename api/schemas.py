"""
Pydantic Request/Response Contracts for the Skin Cancer CDSS FastAPI Service (Section 30).
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class DifferentialCandidate(BaseModel):
    rank: int
    class_code: str
    class_name: str
    probability: float


class SegmentationResponse(BaseModel):
    mask_b64: str
    boundary_b64: str
    overlay_b64: str
    masked_roi_b64: str
    lesion_area_ratio: float
    bbox: List[int]
    fallback_used: bool
    disclaimer: str = "Research Decision Support Prototype — Not for Unsupervised Diagnostic Use."


class PredictResponse(BaseModel):
    top1: DifferentialCandidate
    top3: List[DifferentialCandidate]
    probability_distribution: Dict[str, float]
    calibrated_probabilities: Dict[str, float]
    uncertainty: Dict[str, float]
    review_flag: Dict[str, Any]
    extended_clinical_analysis: Dict[str, Any]
    disclaimer: str = "Research Decision Support Prototype — Not for Unsupervised Diagnostic Use."


class ExplainResponse(BaseModel):
    grad_cam_b64: str
    score_cam_b64: str
    combined_overlay_b64: str
    attribution_validation: Dict[str, Any]
    abcde_cues: Dict[str, Any]
    disclaimer: str = "XAI heatmaps indicate spatial model attribution and do not constitute clinical proof."


class ReviewResponse(BaseModel):
    p_top1_confidence: float
    margin_12: float
    predictive_entropy: float
    epistemic_variance: float
    review_recommended: bool
    status_label: str
    triggers: List[str]
    disclaimer: str = "Research Decision Support Prototype — Not for Unsupervised Diagnostic Use."
