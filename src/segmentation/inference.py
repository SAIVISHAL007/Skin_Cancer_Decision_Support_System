"""
Stage 1 & 2 Segmentation Inference Service — Skin Cancer CDSS
Generates predicted lesion mask, boundary/edge map, confidence map,
mask-conditioned ROI, and overlay visualization.
"""

from typing import Dict, Any, Optional
import cv2
import numpy as np
import torch

from .postprocess import refine_predicted_mask
from .roi import extract_mask_conditioned_roi


def run_segmentation_inference(
    rgb_image: np.ndarray,
    raw_mask_probs: Optional[np.ndarray] = None,
    raw_edge_probs: Optional[np.ndarray] = None,
    has_trained_seg: bool = True,
    roi_mode: str = "crop",
) -> Dict[str, Any]:
    """
    Executes end-to-end Stage 1 (Segmentation) + Stage 2 (Mask-Conditioned ROI) pipeline.
    """
    H, W = rgb_image.shape[:2]
    if raw_mask_probs is None:
        raw_mask_probs = np.zeros((256, 256), dtype=np.float32)
        has_trained_seg = False

    refined_mask = refine_predicted_mask(raw_mask_probs, rgb_image, has_trained_seg=has_trained_seg)
    mask_full = cv2.resize(refined_mask, (W, H))

    # Confidence map in [0, 1]
    conf_map = cv2.resize(raw_mask_probs, (W, H)) if has_trained_seg else mask_full

    # Extract ROI and boundary map
    roi_data = extract_mask_conditioned_roi(rgb_image, mask_full, mode=roi_mode)

    # Create boundary overlay visualization
    overlay = rgb_image.copy()
    bg = roi_data["binary_mask"] == 0
    overlay[bg] = (overlay[bg] * 0.35).astype(np.uint8)
    contours, _ = cv2.findContours(roi_data["binary_mask"] * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 128), 2)

    return {
        "segmentation_mask": roi_data["binary_mask"],
        "lesion_boundary_map": roi_data["boundary_map"],
        "confidence_map": conf_map,
        "overlay_visualization": overlay,
        "masked_full_image": roi_data["masked_full_image"],
        "cropped_roi_image": roi_data["roi_image"],
        "bbox": roi_data["bbox"],
        "lesion_area_ratio": roi_data["lesion_area_ratio"],
        "fallback_used": roi_data["fallback_used"],
    }
