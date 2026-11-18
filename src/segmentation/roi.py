"""
Stage 2 — Mask-Conditioned ROI Isolation Pipeline
Constructs lesion-conditioned representations I_lesion = I ⊙ M supporting:
- Configuration A ('raw'): Unmodified dermoscopic image
- Configuration B ('masked_full'): Background-suppressed full image I_lesion = I ⊙ M
- Configuration C ('crop'): Tightly cropped & padded lesion ROI
Includes empty/invalid mask fallback handling and full audit trail preservation.
"""

from typing import Dict, Any, Tuple
import cv2
import numpy as np


def extract_mask_conditioned_roi(
    rgb_image: np.ndarray,
    mask: np.ndarray,
    mode: str = "crop",
    output_size: Tuple[int, int] = (224, 224),
    background_dim_factor: float = 0.25,
    padding_ratio: float = 0.18,
) -> Dict[str, Any]:
    """
    Applies Stage-2 Mask-Conditioned ROI isolation:
        I_lesion = I ⊙ M
    Args:
        rgb_image: (H, W, 3) uint8 RGB image
        mask: (H_m, W_m) float or binary lesion mask in [0, 1]
        mode: 'raw' (Config A), 'masked_full' (Config B), or 'crop' (Config C)
        output_size: (height, width) target resolution
        background_dim_factor: Soft attenuation factor outside lesion for 'masked_full'
        padding_ratio: Context margin around lesion bounding box for 'crop'
    Returns:
        Dict containing:
            'roi_image': (out_H, out_W, 3) uint8 processed image
            'masked_full_image': (H, W, 3) uint8 I ⊙ M
            'binary_mask': (H, W) uint8 {0, 1}
            'boundary_map': (H, W) uint8 {0, 255} Canny/morphological lesion edge
            'bbox': (x1, y1, x2, y2) bounding box in original coordinates
            'lesion_area_ratio': float fraction of image covered by lesion
            'fallback_used': bool True if mask was empty/invalid and safe fallback was triggered
            'mode': str configuration used
    """
    if rgb_image is None or rgb_image.ndim != 3:
        raise ValueError("rgb_image must be a valid 3-channel RGB numpy array.")

    H, W = rgb_image.shape[:2]
    if mask is None or mask.size == 0:
        resized_mask = np.ones((H, W), dtype=np.float32)
        fallback_used = True
    else:
        mask_f = np.nan_to_num(mask.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        resized_mask = cv2.resize(mask_f, (W, H)) if mask_f.shape[:2] != (H, W) else mask_f
        fallback_used = False

    binary_mask = (resized_mask >= 0.5).astype(np.uint8)
    lesion_pixels = int(binary_mask.sum())
    lesion_area_ratio = float(lesion_pixels) / float(max(1, H * W))

    # Handle empty or microscopically small mask (< 0.5% of image area)
    if lesion_area_ratio < 0.005 or lesion_area_ratio > 0.995:
        fallback_used = True
        # Safe central circular prior fallback
        yy, xx = np.ogrid[:H, :W]
        cy, cx = H / 2.0, W / 2.0
        r_sq = ((xx - cx) / (0.38 * W)) ** 2 + ((yy - cy) / (0.38 * H)) ** 2
        binary_mask = (r_sq <= 1.0).astype(np.uint8)
        lesion_area_ratio = float(binary_mask.sum()) / float(max(1, H * W))

    # Extract lesion boundary map via morphological gradient
    grad_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    boundary_map = cv2.morphologyEx(binary_mask * 255, cv2.MORPH_GRADIENT, grad_kernel)

    # Construct I_lesion = I ⊙ M (softened background so boundary context isn't harsh black step edge)
    soft_mask = cv2.GaussianBlur(binary_mask.astype(np.float32), (7, 7), 0)[..., None]
    eff_mask = soft_mask + (1.0 - soft_mask) * background_dim_factor
    masked_full = np.clip(rgb_image.astype(np.float32) * eff_mask, 0, 255).astype(np.uint8)

    # Compute bounding box
    ys, xs = np.where(binary_mask > 0)
    if len(xs) > 10 and len(ys) > 10:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = int(padding_ratio * bw)
        pad_y = int(padding_ratio * bh)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(W, x2 + pad_x)
        cy2 = min(H, y2 + pad_y)
    else:
        cx1, cy1, cx2, cy2 = 0, 0, W, H

    if mode == "raw":
        selected = rgb_image
    elif mode == "masked_full":
        selected = masked_full
    elif mode == "crop":
        cropped = rgb_image[cy1:cy2, cx1:cx2]
        selected = cropped if cropped.size > 0 else rgb_image
    else:
        raise ValueError(f"Unknown ROI mode '{mode}'. Choose from ['raw', 'masked_full', 'crop'].")

    roi_resized = cv2.resize(selected, (output_size[1], output_size[0]), interpolation=cv2.INTER_AREA)

    return {
        "roi_image": roi_resized,
        "masked_full_image": masked_full,
        "binary_mask": binary_mask,
        "boundary_map": boundary_map,
        "bbox": (cx1, cy1, cx2, cy2),
        "lesion_area_ratio": round(lesion_area_ratio, 4),
        "fallback_used": fallback_used,
        "mode": mode,
    }
