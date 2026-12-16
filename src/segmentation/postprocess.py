"""
Morphological & CIELAB Color-Space Lesion Segmentation Refinement — Skin Cancer CDSS
Provides vignette-compensated 3D CIELAB + texture contrast segmentation and flood-filled
contour refinement so Stage-1 masks are contiguous, hole-free, and immune to dark scope corners.
"""

from typing import Optional, Tuple
import cv2
import numpy as np

cv2.setNumThreads(0)


def _remove_dermoscope_vignette(rgb_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detects dark circular dermatoscope corner vignettes or borders touching the image edges
    and replaces them with the median peripheral skin tone so vignette rings never trigger false masks.
    """
    H, W = rgb_image.shape[:2]
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    yy, xx = np.ogrid[:H, :W]
    cy, cx = H / 2.0, W / 2.0
    r_norm = np.sqrt(((xx - cx) / (0.5 * W)) ** 2 + ((yy - cy) / (0.5 * H)) ** 2)

    dark = ((gray < 55) & (r_norm > 0.58)).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    border_labels = (
        set(np.unique(np.concatenate([labels[0, :], labels[H - 1, :], labels[:, 0], labels[:, W - 1]]))) - {0}
    )

    vignette_mask = np.zeros((H, W), dtype=np.uint8)
    for lbl in border_labels:
        if stats[lbl, cv2.CC_STAT_AREA] < 0.65 * (H * W):
            vignette_mask[labels == lbl] = 1

    if vignette_mask.sum() > 0:
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        vignette_mask = cv2.dilate(vignette_mask, dil_k, iterations=1)
        valid_skin = (vignette_mask == 0) & (r_norm <= 0.86)
        periph_ring = valid_skin & (r_norm >= 0.45) & (r_norm <= 0.75)
        if int(periph_ring.sum()) < 50:
            periph_ring = valid_skin
        fill_rgb = (
            np.median(rgb_image[periph_ring], axis=0).astype(np.uint8)
            if int(periph_ring.sum()) > 0
            else np.array([185, 145, 135], dtype=np.uint8)
        )
        cleaned = rgb_image.copy()
        cleaned[vignette_mask > 0] = fill_rgb
        return cleaned, valid_skin

    return rgb_image.copy(), (r_norm <= 0.88)


def _fill_primary_contour(
    binary_mask: np.ndarray,
    min_area_ratio: float = 0.012,
    max_area_ratio: float = 0.62,
) -> Tuple[np.ndarray, bool]:
    """
    Isolates the primary central lesion contour, flood-fills all internal holes,
    and smooths the outer boundary so the lesion ROI is a single contiguous region.
    Returns (mask_float32, found_valid_contour).
    """
    H, W = binary_mask.shape[:2]
    cy, cx = H / 2.0, W / 2.0
    diag = np.hypot(cx, cy)

    morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, morph_k, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_score = -1.0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_ratio * (H * W) or area > max_area_ratio * (H * W):
            continue
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            c_x = float(M["m10"] / M["m00"])
            c_y = float(M["m01"] / M["m00"])
        else:
            c_x, c_y = cx, cy
        dist = np.hypot(c_x - cx, c_y - cy) / max(1.0, diag)
        if dist > 0.48:
            continue
        score = area * (1.0 - 0.80 * dist)
        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is not None:
        filled = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(filled, [best_cnt], -1, 255, thickness=cv2.FILLED)
        cnt_area = float(cv2.contourArea(best_cnt))
        if cnt_area < 0.035 * (H * W):
            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            filled = cv2.dilate(filled, dil_k, iterations=1)
        hull = cv2.convexHull(best_cnt)
        hull_area = max(1.0, float(cv2.contourArea(hull)))
        if (cnt_area / hull_area) < 0.72:
            hull_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)
            blend = 0.60 * filled.astype(np.float32) + 0.40 * hull_mask.astype(np.float32)
            filled = (blend >= 127.0).astype(np.uint8) * 255
        smooth = cv2.GaussianBlur(filled.astype(np.float32) / 255.0, (9, 9), 0)
        return (smooth >= 0.45).astype(np.float32), True

    yy, xx = np.ogrid[:H, :W]
    r_sq = ((xx - cx) / (0.34 * W)) ** 2 + ((yy - cy) / (0.34 * H)) ** 2
    return (r_sq <= 1.0).astype(np.float32), False


def generate_dermoscopic_lesion_mask(rgb_image: np.ndarray, target_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    Extracts a contiguous skin lesion binary mask from dermoscopic or clinical RGB images:
    1. Removes dark dermatoscope corner vignettes
    2. Suppresses hair artifacts via morphological black-hat median replacement
    3. Isolates anatomical limb/hand silhouette when a non-skin background border is present
    4. Computes 3D CIELAB color + texture deviation from the surrounding peripheral skin baseline
    5. Applies center-weighted Otsu/adaptive thresholding and flood-fills the primary central contour.
    """
    img = cv2.resize(rgb_image, (target_size[1], target_size[0]))
    H, W = img.shape[:2]
    yy, xx = np.ogrid[:H, :W]
    cy, cx = H / 2.0, W / 2.0
    r_norm = np.sqrt(((xx - cx) / (0.5 * W)) ** 2 + ((yy - cy) / (0.5 * H)) ** 2)

    vignette_free, valid_skin = _remove_dermoscope_vignette(img)

    gray = cv2.cvtColor(vignette_free, cv2.COLOR_RGB2GRAY)
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)
    _, hair_mask = cv2.threshold(blackhat, 15, 255, cv2.THRESH_BINARY)
    blurred = cv2.medianBlur(vignette_free, 5)
    clean_img = np.where((hair_mask > 0)[:, :, None], blurred, vignette_free)

    ycrcb = cv2.cvtColor(clean_img, cv2.COLOR_RGB2YCrCb)
    Cr, Cb = ycrcb[:, :, 1].astype(np.float32), ycrcb[:, :, 2].astype(np.float32)
    r_ch = clean_img[:, :, 0].astype(np.int16)
    g_ch = clean_img[:, :, 1].astype(np.int16)
    b_ch = clean_img[:, :, 2].astype(np.int16)
    skin_locus = (
        (Cr >= 133) & (Cr <= 188) & (Cb >= 68) & (Cb <= 127)
        & ((r_ch - g_ch) >= 7) & ((r_ch - b_ch) >= 12)
    )
    skin_cov = float(skin_locus.mean())
    cr_gap = float(np.median(Cr[skin_locus]) - np.median(Cr[~skin_locus])) if 0.08 < skin_cov < 0.90 else 0.0
    border_ring = r_norm >= 0.80
    border_non_pink = float((((r_ch[border_ring] - g_ch[border_ring]) < 4) | ((r_ch[border_ring] - b_ch[border_ring]) < 6)).mean())

    # Apply anatomical limb/hand silhouette erosion strictly when a non-skin background border is present
    if 0.15 <= skin_cov <= 0.85 and cr_gap >= 12.0 and border_non_pink >= 0.35:
        cnts, _ = cv2.findContours(skin_locus.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_skin = np.zeros((H, W), dtype=np.uint8)
        for c in cnts:
            if cv2.contourArea(c) >= 150:
                cv2.drawContours(filled_skin, [c], -1, 1, thickness=cv2.FILLED)
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        eroded_skin = cv2.erode(filled_skin, erode_k) > 0
        if int(eroded_skin.sum()) >= 400:
            valid_skin = eroded_skin

    lab = cv2.cvtColor(clean_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    bg_ring = valid_skin & (r_norm >= 0.45) & (r_norm <= 0.72)
    if int(bg_ring.sum()) < 120:
        p60_L = float(np.percentile(L[valid_skin], 55)) if int(valid_skin.sum()) > 50 else 150.0
        bg_ring = valid_skin & (L >= p60_L)
    if int(bg_ring.sum()) < 50:
        bg_ring = valid_skin

    L_bg = float(np.median(L[bg_ring])) if int(bg_ring.sum()) > 0 else 160.0
    A_bg = float(np.median(A[bg_ring])) if int(bg_ring.sum()) > 0 else 140.0
    B_bg = float(np.median(B[bg_ring])) if int(bg_ring.sum()) > 0 else 130.0

    dL = np.maximum(0.0, L_bg - L) * 1.15
    dA = np.maximum(0.0, A - A_bg) * 1.75
    dB = np.abs(B - B_bg) * 1.10
    color_diff = np.sqrt(dL ** 2 + dA ** 2 + dB ** 2)

    lap = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F))
    tex_energy = cv2.GaussianBlur(lap, (11, 11), 0) * 0.35

    contrast = cv2.GaussianBlur(color_diff + tex_energy, (9, 9), 0)
    spatial_prior = np.exp(-1.35 * (r_norm ** 2)).astype(np.float32)
    spatial_prior[r_norm > 0.76] = 0.0
    weighted = contrast * spatial_prior * valid_skin.astype(np.float32)

    w_norm = cv2.normalize(weighted, np.empty_like(weighted), 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(w_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    valid_vals = w_norm[valid_skin & (r_norm <= 0.74)]
    for pct in [None, 72, 65, 58]:
        if pct is not None and len(valid_vals) > 50:
            p_thresh = float(np.percentile(valid_vals, pct))
            cand_bin = ((w_norm >= max(18.0, p_thresh)) & valid_skin).astype(np.uint8) * 255
        else:
            cand_bin = binary
        filled, ok = _fill_primary_contour(cand_bin, min_area_ratio=0.012, max_area_ratio=0.62)
        if ok and 0.025 <= float(filled.mean()) <= 0.58:
            return filled

    fallback_mask, _ = _fill_primary_contour(binary)
    return fallback_mask


def refine_predicted_mask(raw_mask_probs: Optional[np.ndarray], orig_rgb: np.ndarray, has_trained_seg: bool = False) -> np.ndarray:
    """
    Combines deep network segmentation probabilities with the vignette-free CIELAB morphological contour
    and enforces a contiguous, hole-free lesion mask.
    """
    target_h, target_w = raw_mask_probs.shape[:2] if raw_mask_probs is not None else (256, 256)
    morph_mask = generate_dermoscopic_lesion_mask(orig_rgb, target_size=(target_h, target_w))

    if has_trained_seg and raw_mask_probs is not None:
        raw_bin = (raw_mask_probs >= 0.5).astype(np.float32)
        raw_area = float(raw_bin.mean())
        intersection = float((raw_bin * morph_mask).sum())
        union = float(((raw_bin + morph_mask) > 0).sum()) + 1e-6
        iou = intersection / union

        if 0.08 <= raw_area <= 0.62 and iou >= 0.35:
            combined = ((0.40 * raw_mask_probs + 0.60 * morph_mask) >= 0.45).astype(np.uint8) * 255
            filled, ok = _fill_primary_contour(combined)
            if ok:
                return filled

    return morph_mask
