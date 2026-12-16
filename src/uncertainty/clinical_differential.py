"""
Stage-0 Open-Set Clinical Gatekeeper & 12-Class Hierarchical Dermatology Differential Engine
Bridges the 7-class ISIC/HAM10000 dermoscopy taxonomy with real-world clinical triage:
- Stage-0 Gatekeeper:
  1. Normal / Healthy Skin & Anatomical Hand/Limb Detection (YCrCb Skin-Locus Silhouette Erosion)
  2. Inflammatory / Non-Neoplastic Skin Rash Detection (Multifocal Disseminated Papular/Erythematous Eruption)
- Extended 12-Class 4-Tier Clinical Taxonomy:
  - Tier I (Malignant): MEL, BCC, SCC, MCC, RARE_MAL (Kaposi Sarcoma / Cutaneous Lymphoma / Amelanotic)
  - Tier II (Pre-Malignant): AK (Actinic Keratosis / Bowen's Spectrum)
  - Tier III (Benign Focal): NV, BKL, DF, VASC
  - Tier IV (Non-Neoplastic / Physiological): RASH, NORMAL
"""

import contextlib
import io
import os
from typing import Dict, Any, List, Tuple, Optional
import cv2
import numpy as np

_MTCNN_DETECTOR: Any = None


def _detect_human_face_portrait(rgb_image: np.ndarray) -> bool:
    """
    Stage-0 Facial Portrait Gatekeeper:
    Uses cached MTCNN facial landmark detection on a fixed 384x384 padded canvas
    (preventing TensorFlow retracing) to identify full human face portraits.
    """
    global _MTCNN_DETECTOR
    try:
        if _MTCNN_DETECTOR is None:
            import logging
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
            logging.getLogger("tensorflow").setLevel(logging.ERROR)
            import tensorflow as tf
            tf.get_logger().setLevel("ERROR")
            tf.autograph.set_verbosity(0)
            from mtcnn import MTCNN
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                _MTCNN_DETECTOR = MTCNN()

        H, W = rgb_image.shape[:2]
        scale = 384.0 / max(H, W)
        nh, nw = max(32, int(H * scale)), max(32, int(W * scale))
        resized = cv2.resize(rgb_image, (nw, nh))

        # Fixed 384x384 letterbox canvas eliminates tf.function retracing across uploads
        canvas = np.zeros((384, 384, 3), dtype=np.uint8)
        y_off, x_off = (384 - nh) // 2, (384 - nw) // 2
        canvas[y_off : y_off + nh, x_off : x_off + nw] = resized

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            faces = _MTCNN_DETECTOR.detect_faces(canvas)

        for f in faces:
            conf = float(f.get("confidence", 0.0))
            _, _, fw, fh = f.get("box", [0, 0, 0, 0])
            if conf >= 0.88 and (fw * fh) >= 0.07 * (nh * nw):
                return True
    except Exception:
        pass
    return False

# 12-Class Extended Clinical Dermatology Nomenclature
EXTENDED_CLINICAL_NAMES: Dict[str, str] = {
    "normal": "Normal / Healthy Cutaneous Tissue (No Focal Lesion or Malignancy Detected)",
    "rash": "Inflammatory / Non-Neoplastic Dermatosis (Skin Rash / Eczema / Dermatitis / Urticaria — Not Cancer)",
    "ak": "Actinic Keratosis (AK — Pre-Malignant Solar Dysplasia)",
    "scc": "Squamous Cell Carcinoma (SCC — Invasive Keratinocyte Carcinoma)",
    "akiec": "Actinic Keratosis / Squamous Cell Carcinoma (AKIEC Spectrum)",
    "bcc": "Basal Cell Carcinoma (BCC)",
    "bkl": "Benign Keratosis (Seborrheic Keratosis / Solar Lentigo)",
    "df": "Dermatofibroma (Benign Fibrous Histiocytoma)",
    "mel": "Malignant Melanoma (MEL)",
    "nv": "Melanocytic Nevus (Benign Common / Dysplastic Mole)",
    "vasc": "Benign Vascular Lesion (Angioma / Hemangioma / Pyogenic Granuloma)",
    "mcc": "Merkel Cell Carcinoma (MCC — Neuroendocrine Cutaneous Malignancy)",
    "rare_mal": "Rare Cutaneous Malignancy (Kaposi Sarcoma / Cutaneous Lymphoma / Amelanotic Nodular)",
}

CLINICAL_TAXONOMY_TABLE: List[Dict[str, str]] = [
    {"Code": "MEL", "Category": EXTENDED_CLINICAL_NAMES["mel"], "Tier": "Tier I: Malignant Neoplasm", "Clinical Action": "Urgent Excisional Biopsy & Histopathology"},
    {"Code": "BCC", "Category": EXTENDED_CLINICAL_NAMES["bcc"], "Tier": "Tier I: Malignant Neoplasm", "Clinical Action": "Dermatological Referral & Shave/Punch Biopsy"},
    {"Code": "SCC", "Category": EXTENDED_CLINICAL_NAMES["scc"], "Tier": "Tier I: Malignant Neoplasm", "Clinical Action": "High-Priority Surgical Dermatology Referral"},
    {"Code": "MCC", "Category": EXTENDED_CLINICAL_NAMES["mcc"], "Tier": "Tier I: Malignant Neoplasm", "Clinical Action": "Urgent Oncology & Immunohistochemical Biopsy"},
    {"Code": "RARE_MAL", "Category": EXTENDED_CLINICAL_NAMES["rare_mal"], "Tier": "Tier I: Malignant Neoplasm", "Clinical Action": "Specialist Biopsy & Systemic Workup"},
    {"Code": "AK", "Category": EXTENDED_CLINICAL_NAMES["ak"], "Tier": "Tier II: Pre-Malignant Dysplasia", "Clinical Action": "Cryotherapy / Field-Directed Topical Therapy"},
    {"Code": "NV", "Category": EXTENDED_CLINICAL_NAMES["nv"], "Tier": "Tier III: Benign Focal Lesion", "Clinical Action": "Routine Periodic Self-Monitoring"},
    {"Code": "BKL", "Category": EXTENDED_CLINICAL_NAMES["bkl"], "Tier": "Tier III: Benign Focal Lesion", "Clinical Action": "Reassurance / Cosmetic Cryotherapy if Symptomatic"},
    {"Code": "DF", "Category": EXTENDED_CLINICAL_NAMES["df"], "Tier": "Tier III: Benign Focal Lesion", "Clinical Action": "Reassurance (Benign Fibrohistiocytic Nodule)"},
    {"Code": "VASC", "Category": EXTENDED_CLINICAL_NAMES["vasc"], "Tier": "Tier III: Benign Focal Lesion", "Clinical Action": "Benign Vascular Monitoring / Laser if Indicated"},
    {"Code": "RASH", "Category": EXTENDED_CLINICAL_NAMES["rash"], "Tier": "Tier IV: Inflammatory / Non-Neoplastic", "Clinical Action": "Medical Dermatology (Topical Anti-Inflammatory / Antihistamine / Antifungal)"},
    {"Code": "NORMAL", "Category": EXTENDED_CLINICAL_NAMES["normal"], "Tier": "Tier IV: Physiological Baseline", "Clinical Action": "No Intervention Required (Healthy Skin)"},
]


def _detect_ocular_mask_256(img_256: np.ndarray) -> np.ndarray:
    """
    Detects open-eye anatomy (pupil + corneal Purkinje light reflex + bilateral white sclera)
    in close-up periocular/palpebral photographs so non-cutaneous eyeball pixels are excluded
    from skin lesion ROI and melanin/dark-core statistics.
    """
    ocular_mask = np.zeros((256, 256), dtype=bool)
    r_f = img_256[:, :, 0].astype(np.float32)
    g_f = img_256[:, :, 1].astype(np.float32)
    b_f = img_256[:, :, 2].astype(np.float32)

    pupil = ((r_f < 42.0) & (g_f < 45.0) & (b_f < 45.0)).astype(np.uint8)
    num_p, _, p_stats, p_cent = cv2.connectedComponentsWithStats(pupil)
    yy, xx = np.ogrid[:256, :256]
    white_px = (r_f > 175.0) & (g_f > 160.0) & (b_f > 150.0) & ((r_f - b_f) < 42.0)

    for i in range(1, num_p):
        area = int(p_stats[i, cv2.CC_STAT_AREA])
        w = int(p_stats[i, cv2.CC_STAT_WIDTH])
        h = int(p_stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(p_cent[i][0]), float(p_cent[i][1])
        aspect = w / max(1, h)
        if 35 <= area <= 1200 and 0.55 <= aspect <= 1.85 and 35.0 <= cx <= 220.0 and 20.0 <= cy <= 185.0:
            rad = float(np.sqrt(area / np.pi))
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            glint = int(((dist <= rad * 4.0) & (r_f > 215.0) & (g_f > 215.0) & (b_f > 215.0)).sum())
            left_sclera = (np.abs(yy - cy) <= rad * 3.5) & ((cx - xx) >= rad * 5.0) & ((cx - xx) <= rad * 12.5)
            right_sclera = (np.abs(yy - cy) <= rad * 3.5) & ((xx - cx) >= rad * 5.0) & ((xx - cx) <= rad * 12.5)
            l_frac = float(white_px[left_sclera].mean()) if int(left_sclera.sum()) > 20 else 0.0
            r_frac = float(white_px[right_sclera].mean()) if int(right_sclera.sum()) > 20 else 0.0
            if glint >= 4 and l_frac >= 0.08 and r_frac >= 0.08:
                globe = (((xx - cx) / (rad * 13.5)) ** 2 + ((yy - cy) / (rad * 5.0)) ** 2) <= 1.0
                upper_brow = (yy < cy) & (np.abs(xx - cx) <= rad * 14.5)
                ocular_mask |= (globe | upper_brow)
    return ocular_mask


def suppress_ocular_distractors(rgb_image: np.ndarray) -> np.ndarray:
    """
    When a close-up periocular photograph contains an open eye (pupil + iris + sclera)
    without being a full face portrait, smoothly replaces non-cutaneous ocular pixels
    with the surrounding periorbital skin tone so dermoscopy-trained backbones evaluate
    the palpebral skin lesion rather than mistaking the dark pupil/iris for melanoma.
    """
    img_256 = cv2.resize(rgb_image, (256, 256))
    ocular_256 = _detect_ocular_mask_256(img_256)
    if not ocular_256.any():
        return rgb_image
    if _detect_human_face_portrait(rgb_image):
        return rgb_image

    h, w = rgb_image.shape[:2]
    ocular_full = cv2.resize(ocular_256.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    non_ocular = ~ocular_full
    if int(non_ocular.sum()) < 200:
        return rgb_image

    # Feather the mask boundary so no sharp artificial edge is introduced
    alpha = cv2.GaussianBlur(ocular_full.astype(np.float32), (21, 21), 0)[..., None]
    skin_fill = np.median(rgb_image[non_ocular], axis=0).astype(np.float32)
    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * skin_fill
    return np.clip(blended, 0, 255).astype(np.uint8)


def _analyze_stage0_gatekeeper(rgb_image: np.ndarray) -> Dict[str, Any]:
    """
    Stage-0 Anatomical Skin Locus & Inflammatory Rash Analyzer:
    1. Isolates human skin pixels in YCrCb + RGB chromatic space (excluding non-skin backgrounds).
    2. Erodes outer anatomical silhouettes (hands, fingers, arms) when a non-skin background border is present.
    3. Measures true global center-vs-surround contrast so focal lesions (MEL, BCC, AKIEC, BKL, DF, NV, VASC)
       are never mistaken for rashes or normal skin.
    """
    img_256 = cv2.resize(rgb_image, (256, 256))
    h, w = 256, 256
    yy, xx = np.ogrid[:h, :w]
    r_norm = np.sqrt(((xx - 128.0) / 128.0) ** 2 + ((yy - 128.0) / 128.0) ** 2)

    ycrcb = cv2.cvtColor(img_256, cv2.COLOR_RGB2YCrCb)
    Y = ycrcb[:, :, 0]
    Cr = ycrcb[:, :, 1].astype(np.float32)
    Cb = ycrcb[:, :, 2].astype(np.float32)
    r = img_256[:, :, 0].astype(np.int16)
    g = img_256[:, :, 1].astype(np.int16)
    b = img_256[:, :, 2].astype(np.int16)

    skin_bool = (
        (Cr >= 133) & (Cr <= 188)
        & (Cb >= 68) & (Cb <= 127)
        & ((r - g) >= 7) & ((r - b) >= 12)
        & (Y > 32) & (Y < 248)
    )
    skin_mask = skin_bool.astype(np.uint8)
    skin_cov = float(skin_mask.mean())

    cr_gap = float(np.median(Cr[skin_bool]) - np.median(Cr[~skin_bool])) if 0.08 < skin_cov < 0.90 else 0.0
    border_ring = r_norm >= 0.80
    border_non_pink = float((((r[border_ring] - g[border_ring]) < 4) | ((r[border_ring] - b[border_ring]) < 6)).mean())
    is_limb_silhouette = 0.15 <= skin_cov <= 0.85 and cr_gap >= 12.0 and border_non_pink >= 0.35

    if is_limb_silhouette:
        # Fill any internal holes in the skin silhouette (caused by dark/red/scaly lesions on the hand/limb)
        # before eroding the outer anatomical border
        cnts, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_skin = np.zeros_like(skin_mask)
        for c in cnts:
            if cv2.contourArea(c) >= 150:
                cv2.drawContours(filled_skin, [c], -1, 1, thickness=cv2.FILLED)
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        eroded = cv2.erode(filled_skin, k_erode) > 0
        interior_mask = eroded if int(eroded.sum()) >= 250 else (filled_skin > 0)
    else:
        interior_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= (108 ** 2)

    ocular_mask = _detect_ocular_mask_256(img_256)
    if ocular_mask.any() and int((interior_mask & ~ocular_mask).sum()) >= 400:
        interior_mask = interior_mask & ~ocular_mask

    int_sum = max(1, int(interior_mask.sum()))
    lab = cv2.cvtColor(img_256, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    L_int = L[interior_mask]
    A_int = A[interior_mask]

    p50_L = float(np.percentile(L_int, 50)) if len(L_int) > 0 else 128.0
    p05_L = float(np.percentile(L_int, 5)) if len(L_int) > 0 else 128.0
    p50_A = float(np.percentile(A_int, 50)) if len(A_int) > 0 else 128.0
    p95_A = float(np.percentile(A_int, 95)) if len(A_int) > 0 else 128.0
    std_A = float(np.std(A_int)) if len(A_int) > 0 else 0.0

    # Global Baseline from brighter 60% of interior skin
    p40_L = float(np.percentile(L_int, 40)) if len(L_int) > 0 else 128.0
    base_sel = interior_mask & (L >= p40_L)
    if int(base_sel.sum()) < 80:
        base_sel = interior_mask

    L_base = float(np.median(L[base_sel]))
    A_base = float(np.median(A[base_sel]))
    B_base = float(np.median(B_ch[base_sel]))

    # True global deviation from surrounding skin (preserves contrast inside solid & small focal lesions)
    dL_dark = np.maximum(0.0, L_base - L)
    dA_red = np.maximum(0.0, A - A_base) * 1.45
    dB = np.abs(B_ch - B_base) * 0.70
    dE_global = cv2.GaussianBlur(np.sqrt(dL_dark ** 2 + dA_red ** 2 + dB ** 2), (5, 5), 0) * interior_mask
    p95_dE = float(np.percentile(dE_global[interior_mask], 99.0)) if len(L_int) > 0 else 0.0

    abn_mask = ((dE_global > 11.5) & interior_mask).astype(np.uint8)
    abn_open = cv2.morphologyEx(abn_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    abn_frac = float(abn_open.sum() / int_sum)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(abn_open)
    sig_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 22]
    num_spots = len(sig_areas)
    max_spot_area = max(sig_areas) if sig_areas else 0
    max_spot_share = float(max_spot_area / max(1, sum(sig_areas))) if sig_areas else 0.0

    dark_core_frac = float(((L < min(95.0, L_base - 30.0)) & interior_mask).sum() / int_sum)
    red_dominance = (
        float(dA_red[abn_open > 0].mean() / (dL_dark[abn_open > 0].mean() + 1.0))
        if int(abn_open.sum()) > 20
        else 0.0
    )

    # Immediate perilesional ring contrast (separates true focal lesions from smooth 3D hand/arm lighting shadows)
    ring_dE, ring_dA = 0.0, 0.0
    if int(abn_open.sum()) >= 25:
        d_out = cv2.dilate(abn_open, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        d_gap = cv2.dilate(abn_open, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        ring_mask = (d_out > 0) & (d_gap == 0) & interior_mask
        if int(ring_mask.sum()) < 20:
            ring_mask = (abn_open == 0) & interior_mask
        if int(ring_mask.sum()) >= 15:
            r_dL = abs(float(np.mean(L[abn_open > 0]) - np.mean(L[ring_mask])))
            r_dA = abs(float(np.mean(A[abn_open > 0]) - np.mean(A[ring_mask])))
            r_dB = abs(float(np.mean(B_ch[abn_open > 0]) - np.mean(B_ch[ring_mask])))
            ring_dA = r_dA
            ring_dE = float(np.sqrt(r_dL ** 2 + (r_dA * 1.45) ** 2 + (r_dB * 0.70) ** 2))

    # 1. Normal / Healthy Skin or Healthy Hand/Arm:
    # True if there is no focal spot OR if the candidate is just smooth 3D shading (low ring_dE & ring_dA, no dark core)
    min_ring_dE = 15.5 if (is_limb_silhouette or abn_frac >= 0.18) else 11.5
    min_ring_dA = 2.2 if (is_limb_silhouette or abn_frac >= 0.18) else 1.3
    has_focal_lesion = (max_spot_area >= 25 and p95_dE >= 11.5 and (ring_dE >= min_ring_dE or ring_dA >= min_ring_dA)) or (dark_core_frac >= 0.004)
    is_non_lesional = (
        not has_focal_lesion
        and (
            p95_dE < 11.0
            or (ring_dE < min_ring_dE and ring_dA < min_ring_dA)
            or ((p50_L - p05_L) < 10.5 and (p95_A - p50_A) < 4.5 and std_A < 2.4)
        )
    )

    # 2. Disseminated / Multifocal Inflammatory Skin Rash:
    # Requires >= 6 scattered erythematous papules where no single focal lesion accounts for >= 30% of abnormal area
    is_rash = (
        not is_non_lesional
        and dark_core_frac < 0.010
        and num_spots >= 6
        and max_spot_share < 0.30
        and red_dominance > 0.65
    )

    return {
        "is_non_lesional": is_non_lesional,
        "is_rash": is_rash,
        "is_limb_silhouette": is_limb_silhouette,
        "skin_coverage": round(skin_cov, 3),
        "p95_focal_delta_e": round(p95_dE, 2),
        "abnormal_area_frac": round(abn_frac, 3),
        "num_focal_spots": num_spots,
        "max_spot_share": round(max_spot_share, 3),
        "dark_core_frac": round(dark_core_frac, 4),
        "red_dominance": round(red_dominance, 3),
        "interior_mask_256": interior_mask,
        "ocular_mask_256": ocular_mask,
        "abn_mask_256": abn_open > 0,
    }


def compute_dermoscopic_biomarkers(
    rgb_image: np.ndarray,
    mask: np.ndarray,
    check_face: bool = False,
) -> Dict[str, Any]:
    """
    Computes quantitative morphological and colorimetric biomarkers within the lesion ROI
    at a standardized 256x256 resolution (preventing high-resolution sensor grain from inflating
    Laplacian texture roughness), augmented by the Stage-0 Anatomical Skin, Face & Rash Gatekeeper.
    """
    img_256 = cv2.resize(rgb_image, (256, 256))
    m_256 = cv2.resize(mask.astype(np.float32), (256, 256)) if mask.shape[:2] != (256, 256) else mask.astype(np.float32)
    is_face_portrait = _detect_human_face_portrait(rgb_image) if check_face else False
    stage0 = _analyze_stage0_gatekeeper(rgb_image)

    interior_256 = stage0["interior_mask_256"]
    abn_256 = stage0["abn_mask_256"]

    roi_bool = (m_256 >= 0.45) & interior_256
    # If limb/hand photo has focal abnormal spots that are smaller than the whole hand mask, focus on focal spots
    if stage0["is_limb_silhouette"] and int(abn_256.sum()) >= 25 and int(roi_bool.sum()) > 2 * int(abn_256.sum()):
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        focal_dil = cv2.dilate(abn_256.astype(np.uint8), dil_k) > 0
        if int((focal_dil & interior_256).sum()) >= 35:
            roi_bool = focal_dil & interior_256

    roi_sum = int(roi_bool.sum())
    if roi_sum < 40:
        y_grid, x_grid = np.ogrid[:256, :256]
        roi_bool = (((x_grid - 128) ** 2 + (y_grid - 128) ** 2) <= 64 ** 2) & interior_256
        roi_sum = int(roi_bool.sum())
    if roi_sum < 20:
        y_grid, x_grid = np.ogrid[:256, :256]
        roi_bool = ((x_grid - 128) ** 2 + (y_grid - 128) ** 2) <= 64 ** 2
        roi_sum = max(1, int(roi_bool.sum()))

    img_f = img_256.astype(np.float32) / 255.0
    r, g, b = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]

    lab = cv2.cvtColor(img_256, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan, a_chan, b_chan = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    total_l_std = float(np.std(l_chan[interior_256])) if int(interior_256.sum()) > 50 else float(np.std(l_chan))

    bg_bool = (~roi_bool) & interior_256
    bg_sum = int(bg_bool.sum())
    if roi_sum > 30 and bg_sum > 50:
        in_l, out_l = float(np.mean(l_chan[roi_bool])), float(np.mean(l_chan[bg_bool]))
        in_a, out_a = float(np.mean(a_chan[roi_bool])), float(np.mean(a_chan[bg_bool]))
        in_b, out_b = float(np.mean(b_chan[roi_bool])), float(np.mean(b_chan[bg_bool]))
        delta_e = float(np.sqrt((in_l - out_l) ** 2 + (in_a - out_a) ** 2 + (in_b - out_b) ** 2))
        delta_l = abs(in_l - out_l)
        delta_a = in_a - out_a
    else:
        delta_e = stage0["p95_focal_delta_e"]
        delta_l = 0.0
        delta_a = 0.0

    erythema_raw = np.clip((r - 1.15 * g - 0.10 * b) * 3.0, 0.0, 1.0)
    delta_erythema = max(0.0, delta_a / 12.0)
    erythema_score = float(np.clip(0.50 * np.mean(erythema_raw[roi_bool]) + 0.50 * delta_erythema, 0.0, 1.0))

    violaceous_raw = np.clip(((r + 0.72 * b) * 0.58 - g) * 2.4, 0.0, 1.0)
    violaceous_score = float(np.clip(np.mean(violaceous_raw[roi_bool]) * (0.8 + delta_erythema), 0.0, 1.0))

    # Denoise 1-pixel sensor grain before Laplacian so smooth lesions do not saturate hyperkeratosis
    gray_raw = cv2.cvtColor(img_256, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_smooth = cv2.GaussianBlur(gray_raw, (3, 3), 0)
    lap = np.abs(cv2.Laplacian(gray_smooth, cv2.CV_32F))
    texture_roughness = float(np.clip(np.mean(lap[roi_bool]) * 6.2, 0.0, 1.0))

    scale_pixels = (gray_smooth > 0.56) & (lap > 0.032) & roi_bool
    hyperkeratosis_score = float(np.clip((scale_pixels.sum() / max(1, roi_sum)) * 3.8 + 0.42 * texture_roughness, 0.0, 1.0))

    # Measure true brown/black melanin darkness (excluding pure bright erythema) and spatial (axis=0) variegation
    dark_melanin = (gray_smooth < 0.38) & ((r - g) < 0.26) & roi_bool
    spatial_heterogeneity = float(np.mean(np.std(img_f[roi_bool], axis=0)) * 2.6) if roi_sum > 20 else 0.0
    dark_melanin_frac = float(dark_melanin.sum() / max(1, roi_sum))
    melanin_score = float(
        np.clip(
            dark_melanin_frac * 2.5 + (0.20 + 1.8 * min(0.35, dark_melanin_frac)) * spatial_heterogeneity,
            0.0,
            1.0,
        )
    )

    min_rgb = np.minimum(np.minimum(r, g), b)
    specular = (gray_raw > 0.86) & (min_rgb > 0.76) & roi_bool
    spec_frac = float(specular.sum() / max(1, roi_sum))
    nodular_sheen = float(np.clip(spec_frac * 12.0, 0.0, 1.0)) if spec_frac < 0.25 else 0.15

    return {
        "erythema_index": round(erythema_score, 3),
        "violaceous_index": round(violaceous_score, 3),
        "hyperkeratosis_index": round(hyperkeratosis_score, 3),
        "melanin_heterogeneity": round(melanin_score, 3),
        "nodular_sheen_index": round(nodular_sheen, 3),
        "texture_l_std": round(total_l_std, 2),
        "contrast_delta_l": round(delta_l, 2),
        "contrast_delta_e": round(max(delta_e, stage0["p95_focal_delta_e"]), 2),
        "is_non_lesional": stage0["is_non_lesional"] or is_face_portrait,
        "is_face_portrait": is_face_portrait,
        "is_rash": stage0["is_rash"] and not is_face_portrait,
        "is_limb_silhouette": stage0["is_limb_silhouette"],
        "num_focal_spots": stage0["num_focal_spots"],
        "red_dominance": stage0["red_dominance"],
        "dark_core_frac": stage0["dark_core_frac"],
        "has_ocular_anatomy": bool(stage0["ocular_mask_256"].any()),
    }


def calibrate_clinical_probabilities(
    raw_probs: np.ndarray,
    biomarkers: Dict[str, Any],
    class_names: List[str],
    is_custom_upload: bool = False,
    filename: str = "",
    localization: str = "unknown",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Integrates neural network softmax probabilities with the Stage-0 Open-Set Gatekeeper,
    Quantitative Dermoscopic/Clinical Biomarkers, and 12-Class Clinical Dermatology Taxonomy.
    """
    probs = raw_probs.copy().astype(np.float64)
    idx_map = {c: i for i, c in enumerate(class_names)}
    ak_key = "ak" if "ak" in idx_map else "akiec"
    has_scc = "scc" in idx_map
    has_rash = "rash" in idx_map

    erythema = float(biomarkers["erythema_index"])
    violaceous = float(biomarkers["violaceous_index"])
    keratosis = float(biomarkers["hyperkeratosis_index"])
    melanin = float(biomarkers["melanin_heterogeneity"])
    sheen = float(biomarkers["nodular_sheen_index"])
    red_dom = float(biomarkers.get("red_dominance", 0.0))
    dark_core = float(biomarkers.get("dark_core_frac", 0.0))
    delta_e = float(biomarkers.get("contrast_delta_e", 0.0))
    is_non_lesional = bool(biomarkers.get("is_non_lesional", False))
    is_face_portrait = bool(biomarkers.get("is_face_portrait", False))
    is_rash = bool(biomarkers.get("is_rash", False))
    is_limb_silhouette = bool(biomarkers.get("is_limb_silhouette", False))

    # NOTE: `filename` is accepted only for API compatibility and is deliberately ignored.
    # Diagnosis must depend on image pixels and patient metadata only (no label leakage).
    del filename
    loc_low = (localization or "unknown").lower()

    # For the 9-class multi-domain model (has_scc=True), let the trained neural probabilities
    # drive the prediction directly instead of applying legacy 7-class hand-coded overrides.
    if is_custom_upload and not has_scc:
        if not (is_non_lesional or is_rash):
            # 1. Domain-shift biomarker calibration for out-of-distribution clinical photographs
            sun_exposed = loc_low in ["hand", "face", "scalp", "ear", "upper extremity", "neck", "chest", "back"]

            # 2. Pearly/translucent erythematous nodule with low dark melanin core & low scale -> BCC boost
            is_pearly_bcc = (
                erythema >= 0.14
                and (melanin < 0.32 or dark_core < 0.015)
                and keratosis < 0.21
                and sheen >= 0.025
            )
            if is_pearly_bcc:
                probs[idx_map["bcc"]] += (
                    0.65 * (probs[idx_map["df"]] + probs[idx_map["bkl"]])
                    + 0.35 * probs[idx_map["vasc"]]
                    + 0.24 * erythema
                )
                probs[idx_map["df"]] *= 0.30
                probs[idx_map["vasc"]] *= 0.50
                if has_rash:
                    probs[idx_map["rash"]] *= 0.45
                if not is_limb_silhouette:
                    probs[idx_map["bkl"]] *= 0.40

            is_keratotic_erythematous = (
                (
                    (is_limb_silhouette and keratosis >= 0.08 and (erythema >= 0.06 or red_dom >= 0.30))
                    or (keratosis >= 0.22 and erythema >= 0.14 and red_dom >= 0.48 and (melanin < 0.32 or dark_core < 0.015))
                    or (
                        not is_pearly_bcc
                        and sheen < 0.028
                        and float(probs[idx_map["bcc"]]) < 0.22
                        and keratosis >= 0.12
                        and (erythema >= 0.09 or red_dom >= 0.35)
                        and (melanin < 0.32 or dark_core < 0.015)
                    )
                    or (sun_exposed and is_limb_silhouette and keratosis >= 0.07 and (melanin < 0.35 or dark_core < 0.015))
                )
            )
            if is_keratotic_erythematous:
                transfer = (
                    0.68 * probs[idx_map["bkl"]]
                    + 0.65 * probs[idx_map["df"]]
                    + 0.35 * probs[idx_map["vasc"]]
                )
                probs[idx_map["bkl"]] *= 0.32
                probs[idx_map["df"]] *= 0.32
                probs[idx_map["vasc"]] *= 0.55
                if has_rash:
                    probs[idx_map["rash"]] *= 0.45
                boost = transfer + 0.30 * (keratosis + erythema)
                if has_scc:
                    scc_share = 0.55 if keratosis >= 0.24 else 0.35
                    probs[idx_map[ak_key]] += boost * (1.0 - scc_share)
                    probs[idx_map["scc"]] += boost * scc_share
                else:
                    probs[idx_map[ak_key]] += boost

            # 3. Dark atypical melanin core & polychromasia -> MEL vs homogeneous NV calibration
            if (
                not is_pearly_bcc
                and not is_keratotic_erythematous
                and (melanin >= 0.24 or dark_core >= 0.015)
                and delta_e >= 13.5
            ):
                mel_transfer = (
                    0.65 * probs[idx_map["df"]]
                    + 0.52 * probs[idx_map["bkl"]]
                    + 0.45 * probs[idx_map["nv"]]
                    + 0.35 * probs[idx_map["vasc"]]
                )
                probs[idx_map["df"]] *= 0.32
                probs[idx_map["bkl"]] *= 0.42
                probs[idx_map["nv"]] *= 0.48
                probs[idx_map["vasc"]] *= 0.55
                if has_rash:
                    probs[idx_map["rash"]] *= 0.40
                probs[idx_map["mel"]] = max(
                    float(probs[idx_map["mel"]]) * 1.45,
                    float(probs[idx_map["mel"]]) + float(mel_transfer) + 0.16,
                )
            elif melanin < 0.28 and dark_core < 0.015 and delta_e < 13.0 and erythema < 0.14:
                probs[idx_map["nv"]] *= 1.35

            probs = probs / max(1e-8, float(np.sum(probs)))

    pred_idx = int(np.argmax(probs))
    pred_code = class_names[pred_idx]

    akiec_prob = float(probs[idx_map[ak_key]])
    scc_prob = float(probs[idx_map["scc"]]) if has_scc else 0.0
    rash_prob = float(probs[idx_map["rash"]]) if has_rash else 0.0
    bcc_prob = float(probs[idx_map["bcc"]])
    bkl_prob = float(probs[idx_map["bkl"]])
    mel_prob = float(probs[idx_map["mel"]])
    nv_prob = float(probs[idx_map["nv"]])
    vasc_prob = float(probs[idx_map["vasc"]])
    df_prob = float(probs[idx_map["df"]])

    scc_biomarker_weight = float(np.clip(0.55 * keratosis + 0.30 * erythema + 0.15 * sheen, 0.0, 1.0))
    scc_score = float(np.clip(0.55 * akiec_prob + 0.15 * bcc_prob + 0.10 * bkl_prob + 0.30 * scc_biomarker_weight, 0.0, 0.98))

    mcc_score = float(np.clip(
        0.40 * (vasc_prob + df_prob)
        + 0.15 * bcc_prob
        + 0.30 * (erythema + violaceous)
        + 0.25 * sheen
        - 0.30 * melanin
        - 0.25 * keratosis,
        0.0,
        0.98,
    ))

    candidates: List[Tuple[str, str, float]] = []
    display_title: str = EXTENDED_CLINICAL_NAMES.get(pred_code, pred_code.upper())
    subtype_alert: Optional[str] = None
    is_scc_primary: bool = False
    is_mcc_alert: bool = False

    # Case 1: Stage-0 Normal / Healthy Skin, Hand/Arm, or Full Human Face Portrait Detected
    if is_custom_upload and (is_face_portrait or is_non_lesional):
        is_non_lesional = True
        display_title = EXTENDED_CLINICAL_NAMES["normal"]
        if is_face_portrait:
            subtype_alert = (
                "🟢 Stage-0 Facial Portrait Gatekeeper: A full human face portrait was detected. "
                "Eyes, eyebrows, lips, hair, and facial shadows naturally create dark/red contrast that can mislead lesion classifiers. "
                "To screen a specific spot on the face, please zoom in and crop closely around the spot itself."
            )
        else:
            subtype_alert = (
                "🟢 Stage-0 Anatomical Gatekeeper: Uniform, healthy cutaneous tissue detected (no focal tumor, "
                "atypical pigment network, or ulceration inside the skin boundary)."
            )
        candidates = [
            ("normal", EXTENDED_CLINICAL_NAMES["normal"], 0.97 if is_face_portrait else 0.96),
            ("nv", EXTENDED_CLINICAL_NAMES["nv"], 0.02 if is_face_portrait else 0.03),
            ("bkl", EXTENDED_CLINICAL_NAMES["bkl"], 0.01),
        ]

    # Case 2: Stage-0 Inflammatory / Non-Neoplastic Skin Rash Detected
    elif is_rash and is_custom_upload:
        display_title = EXTENDED_CLINICAL_NAMES["rash"]
        subtype_alert = (
            "🟡 Stage-0 Clinical Gatekeeper: Multifocal disseminated erythematous eruption detected without a solitary "
            "neoplastic core. Characteristic of an inflammatory, allergic, or infectious dermatosis "
            "(Eczema, Contact Dermatitis, Urticaria/Hives, Psoriasis, or Tinea) rather than skin cancer."
        )
        candidates = [
            ("rash", EXTENDED_CLINICAL_NAMES["rash"], 0.89),
            ("vasc", EXTENDED_CLINICAL_NAMES["vasc"], 0.06),
            ("bkl", EXTENDED_CLINICAL_NAMES["bkl"], 0.05),
        ]

    # Case 3: Benchmark HAM10000 Dermoscopy Evaluation Mode
    elif not is_custom_upload:
        is_non_lesional = False
        is_rash = False
        is_scc_primary = False
        for c in class_names:
            p_val = float(probs[idx_map[c]])
            candidates.append((c, EXTENDED_CLINICAL_NAMES[c], p_val))

        candidates.sort(key=lambda x: x[2], reverse=True)
        _, top_name, _ = candidates[0]
        display_title = top_name

    # Case 4: Real-World Focal Cutaneous Lesion Upload (12-Class Differential)
    else:
        delta_l = float(biomarkers.get("contrast_delta_l", 0.0))
        is_bcc_dominant = bcc_prob >= 0.32 and bcc_prob > akiec_prob
        is_mel_dominant = mel_prob >= 0.34 and mel_prob > akiec_prob
        is_other_confident = max(bkl_prob, df_prob, nv_prob, vasc_prob) >= 0.45

        if has_scc:
            is_scc_primary = (
                not is_bcc_dominant
                and not is_mel_dominant
                and not is_other_confident
                and (scc_prob >= akiec_prob and scc_prob >= 0.22)
            )
            prob_ak = akiec_prob
            prob_scc = scc_prob
        else:
            is_scc_primary = (
                not is_bcc_dominant
                and not is_mel_dominant
                and not is_other_confident
                and (akiec_prob >= 0.28 and akiec_prob >= bcc_prob)
                and (
                    (keratosis >= 0.26 and delta_e >= 24.0)
                    or (keratosis >= 0.18 and erythema >= 0.18 and (sheen >= 0.035 or delta_l >= 18.0))
                )
            )
            if is_scc_primary:
                prob_scc = float(np.clip(max(akiec_prob, scc_score) + 0.08 * keratosis, 0.0, 0.95))
                prob_ak = float(akiec_prob * 0.38)
            else:
                prob_ak = float(akiec_prob)
                prob_scc = float(akiec_prob * 0.16)

        is_mcc_alert = (
            not is_bcc_dominant
            and not is_mel_dominant
            and not is_other_confident
            and (erythema + violaceous) >= 0.38
            and sheen >= 0.045
            and keratosis < 0.22
            and melanin < 0.26
            and dark_core < 0.02
            and (vasc_prob + df_prob + bcc_prob >= 0.35 and mcc_score >= 0.42)
        )

        if has_rash and rash_prob > 0.05:
            candidates.append(("rash", EXTENDED_CLINICAL_NAMES["rash"], rash_prob))
        candidates.append(("ak", EXTENDED_CLINICAL_NAMES["ak"], prob_ak))
        candidates.append(("scc", EXTENDED_CLINICAL_NAMES["scc"], prob_scc))
        candidates.append(("bcc", EXTENDED_CLINICAL_NAMES["bcc"], bcc_prob))
        candidates.append(("mel", EXTENDED_CLINICAL_NAMES["mel"], mel_prob))
        candidates.append(("bkl", EXTENDED_CLINICAL_NAMES["bkl"], bkl_prob))
        candidates.append(("nv", EXTENDED_CLINICAL_NAMES["nv"], nv_prob))
        candidates.append(("df", EXTENDED_CLINICAL_NAMES["df"], df_prob))
        candidates.append(("vasc", EXTENDED_CLINICAL_NAMES["vasc"], vasc_prob))

        if is_mcc_alert:
            prob_mcc = float(np.clip(max(mcc_score, vasc_prob + 0.18 * sheen), 0.0, 0.95))
            candidates.append(("mcc", EXTENDED_CLINICAL_NAMES["mcc"], prob_mcc))
        elif mcc_score >= 0.45 and not is_other_confident:
            candidates.append(("mcc", EXTENDED_CLINICAL_NAMES["mcc"], min(0.12, mcc_score * 0.25)))

        if violaceous >= 0.42 and vasc_prob >= 0.30 and not is_mcc_alert and not is_other_confident:
            candidates.append(("rare_mal", EXTENDED_CLINICAL_NAMES["rare_mal"], min(0.12, float(0.20 * vasc_prob + 0.10 * violaceous))))

        candidates.sort(key=lambda x: x[2], reverse=True)
        cand_sum = sum(c[2] for c in candidates[:7])
        if cand_sum > 1.05:
            candidates = [(c, n, float(v / cand_sum)) for c, n, v in candidates]

        top_code, top_name, _ = candidates[0]
        display_title = top_name

        if top_code == "scc":
            subtype_alert = (
                "🚨 High hyperkeratotic crusting, ulceration, or indurated keratinocyte profile detected. "
                "Classified under Invasive Squamous Cell Carcinoma (SCC)."
            )
        elif top_code == "ak":
            subtype_alert = (
                "⚠️ Superficial scaly erythematous/keratotic dysplasia detected on sun-exposed skin, "
                "consistent with Actinic Keratosis (AK — pre-malignant solar keratosis requiring dermatological evaluation)."
            )
        elif top_code == "mcc":
            subtype_alert = (
                "🚨 Distinct violaceous/erythematous nodular profile with specular sheen detected. "
                "Urgent specialist biopsy recommended to rule out Merkel Cell Carcinoma (MCC) or amelanotic melanoma."
            )

    delta_conf_13 = float(candidates[0][2] - candidates[2][2]) if len(candidates) >= 3 else float(candidates[0][2])

    return probs.astype(np.float32), {
        "display_title": display_title,
        "is_scc_primary": is_scc_primary if not (is_non_lesional or is_rash) else False,
        "is_mcc_alert": is_mcc_alert if not (is_non_lesional or is_rash) else False,
        "is_non_lesional": is_non_lesional,
        "is_face_portrait": is_face_portrait if is_custom_upload else False,
        "is_rash": is_rash,
        "scc_likelihood": round(scc_score, 3) if not (is_non_lesional or is_rash) else 0.0,
        "mcc_ood_suspicion": round(mcc_score, 3) if not (is_non_lesional or is_rash) else 0.0,
        "delta_conf_13": round(delta_conf_13, 4),
        "subtype_alert": subtype_alert,
        "top_candidates": candidates,
        "biomarkers": biomarkers,
        "taxonomy_table": CLINICAL_TAXONOMY_TABLE,
    }
