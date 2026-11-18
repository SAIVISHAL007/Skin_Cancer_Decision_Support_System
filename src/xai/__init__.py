"""
Explainable AI (XAI) Package — Skin Cancer CDSS
Includes Grad-CAM, Score-CAM, Inside-vs-Outside Lesion Attribution Mass Validation, and ABCDE Cues.
"""

from .gradcam import GradCAM, overlay_cam_and_contour
from .score_cam import ScoreCAM
from .evaluation import evaluate_xai_attribution_mass, compute_abcde_clinical_cues

__all__ = [
    "GradCAM",
    "ScoreCAM",
    "overlay_cam_and_contour",
    "evaluate_xai_attribution_mass",
    "compute_abcde_clinical_cues",
]
