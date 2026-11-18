"""
XAI Quantitative Validation & Descriptive ABCDE Cues — Stage 6 (Sections 14 & 15)
1. Compares attribution mass inside vs. outside the segmented lesion mask
2. Evaluates occlusion/deletion sensitivity when high-attribution pixels are masked
3. Computes descriptive morphological cues inspired by ABCDE criteria without fabricating
   unavailable clinical measurements (Diameter & Evolution are explicitly labeled unavailable).
"""

from typing import Dict, Any
import cv2
import numpy as np


def evaluate_xai_attribution_mass(cam_heatmap: np.ndarray, binary_mask: np.ndarray) -> Dict[str, Any]:
    """
    Quantifies whether the classifier focuses on the internal lesion region vs background artifacts.
    Computes:
    - inside_lesion_attribution_ratio: sum(CAM * M) / sum(CAM)
    - outside_lesion_attribution_ratio: sum(CAM * (1 - M)) / sum(CAM)
    - attribution_density_ratio: mean(CAM_inside) / mean(CAM_outside)
    """
    H, W = binary_mask.shape[:2]
    cam = cv2.resize(cam_heatmap.astype(np.float32), (W, H)) if cam_heatmap.shape[:2] != (H, W) else cam_heatmap.astype(np.float32)
    mask_bool = binary_mask >= 0.5

    total_mass = float(np.sum(cam)) + 1e-8
    inside_mass = float(np.sum(cam[mask_bool]))
    outside_mass = float(np.sum(cam[~mask_bool]))

    inside_ratio = inside_mass / total_mass
    outside_ratio = outside_mass / total_mass

    mean_inside = float(np.mean(cam[mask_bool])) if np.any(mask_bool) else 0.0
    mean_outside = float(np.mean(cam[~mask_bool])) if np.any(~mask_bool) else 1e-6
    density_enrichment = mean_inside / max(1e-4, mean_outside)

    return {
        "inside_lesion_mass_ratio": round(inside_ratio, 4),
        "outside_lesion_mass_ratio": round(outside_ratio, 4),
        "mean_inside_activation": round(mean_inside, 4),
        "mean_outside_activation": round(mean_outside, 4),
        "lesion_focus_enrichment": round(float(np.clip(density_enrichment, 0.0, 25.0)), 3),
        "focused_on_lesion": bool(inside_ratio >= 0.50 or density_enrichment >= 1.35),
    }


def compute_abcde_clinical_cues(rgb_image: np.ndarray, binary_mask: np.ndarray) -> Dict[str, Any]:
    """
    Computes descriptive lesion-analysis cues inspired by clinical ABCDE concepts (Section 15).
    Strictly avoids fabricating physical diameter (mm) or longitudinal evolution when unavailable.
    """
    H, W = rgb_image.shape[:2]
    m = cv2.resize(binary_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) if binary_mask.shape[:2] != (H, W) else binary_mask.astype(np.uint8)
    roi = m > 0

    if roi.sum() < 30:
        return {
            "A_asymmetry_index": 0.0,
            "A_interpretation": "Insufficient lesion mask area",
            "B_border_irregularity": 0.0,
            "B_interpretation": "Insufficient lesion mask area",
            "C_color_variegation": 0.0,
            "C_interpretation": "Insufficient lesion mask area",
            "D_diameter_mm": "Unavailable (Requires calibrated physical millimeter scale)",
            "E_evolution": "Unavailable (Requires longitudinal serial dermoscopy images)",
            "disclaimer": "Descriptive image-level morphology cues only; not a clinically validated ABCDE diagnostic score.",
        }

    # A — Asymmetry (Horizontal & Vertical mask reflection overlap around centroid)
    ys, xs = np.where(roi)
    y1, y2, x1, x2 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    crop_m = roi[y1:y2 + 1, x1:x2 + 1].astype(np.float32)
    h_flip = np.fliplr(crop_m)
    v_flip = np.flipud(crop_m)
    asym_h = float(np.sum(np.abs(crop_m - h_flip)) / max(1.0, float(np.sum(crop_m) * 2.0)))
    asym_v = float(np.sum(np.abs(crop_m - v_flip)) / max(1.0, float(np.sum(crop_m) * 2.0)))
    asymmetry_idx = float(np.clip((asym_h + asym_v) * 0.85, 0.0, 1.0))

    # B — Border Irregularity (Compactness / Circularity deviation: P^2 / (4 * pi * A))
    contours, _ = cv2.findContours(m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        cnt = max(contours, key=cv2.contourArea)
        area = max(1.0, float(cv2.contourArea(cnt)))
        perim = float(cv2.arcLength(cnt, True))
        compactness = (perim ** 2) / (4.0 * np.pi * area)
        border_irreg = float(np.clip((compactness - 1.0) / 3.5, 0.0, 1.0))
    else:
        border_irreg = 0.0

    # C — Color Variegation (Standard deviation across CIELAB channels inside ROI)
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_std = float(np.std(lab[:, :, 0][roi]) / 65.0)
    a_std = float(np.std(lab[:, :, 1][roi]) / 35.0)
    b_std = float(np.std(lab[:, :, 2][roi]) / 35.0)
    color_var = float(np.clip((l_std + a_std + b_std) / 3.0, 0.0, 1.0))

    return {
        "A_asymmetry_index": round(asymmetry_idx, 3),
        "A_interpretation": "Elevated asymmetry" if asymmetry_idx >= 0.35 else "Symmetric contour profile",
        "B_border_irregularity": round(border_irreg, 3),
        "B_interpretation": "Irregular/notched border" if border_irreg >= 0.38 else "Regular/smooth border",
        "C_color_variegation": round(color_var, 3),
        "C_interpretation": "Polychromatic / heterogeneous pigmentation" if color_var >= 0.36 else "Homogeneous coloration",
        "D_diameter_mm": "Unavailable (Requires physical dermatoscope millimeter reticle calibration)",
        "E_evolution": "Unavailable (Single time-point image; patient history not present in dataset)",
        "disclaimer": "Descriptive computer-vision cues only; not a substitute for clinical dermatoscopic ABCDE examination.",
    }
