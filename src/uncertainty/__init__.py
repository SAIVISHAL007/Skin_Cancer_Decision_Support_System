"""
Uncertainty Quantification & Selective Prediction Package — Skin Cancer CDSS
"""

from .mc_dropout import MCDropoutEstimator
from .abstain import ClinicalAbstainPolicy
from .clinical_differential import (
    EXTENDED_CLINICAL_NAMES,
    compute_dermoscopic_biomarkers,
    calibrate_clinical_probabilities,
)
from .selective_prediction import (
    compute_pointwise_uncertainty,
    compute_top_k_capture_rate,
    compute_coverage_risk_curve,
    evaluate_specialist_review_flag,
)

__all__ = [
    "MCDropoutEstimator",
    "ClinicalAbstainPolicy",
    "EXTENDED_CLINICAL_NAMES",
    "compute_dermoscopic_biomarkers",
    "calibrate_clinical_probabilities",
    "compute_pointwise_uncertainty",
    "compute_top_k_capture_rate",
    "compute_coverage_risk_curve",
    "evaluate_specialist_review_flag",
]
