"""
Data Augmentation, Color Constancy & Transformation Pipelines — Skin Cancer CDSS
Uses Albumentations with ImageNet normalization (matching pretrained ConvNeXt + Swin backbones)
and Shades-of-Gray Color Constancy for real-world clinical & web image generalization.
"""

from typing import Tuple, List, Optional
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Standard ImageNet Mean & Std required by pretrained ConvNeXt and Swin Transformer backbones
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def apply_color_constancy(img: np.ndarray, power: int = 6, blend_ratio: float = 0.35, gamma: Optional[float] = None) -> np.ndarray:
    """
    Gentle Shades-of-Gray Color Constancy (Barata et al., IEEE J-BHI).
    Blends 35% normalized white-balance with 65% authentic skin tone to prevent
    stripping out clinical erythema/vascular redness in AK, SCC, BCC, and MCC.
    """
    img_float = img.astype(np.float32)
    if gamma is not None:
        img_float = np.power(img_float / 255.0, gamma) * 255.0

    # Minkowski norm (p=6) per RGB channel
    norm_vec = np.power(np.mean(np.power(img_float, power), axis=(0, 1)), 1.0 / power)
    norm_vec = np.maximum(norm_vec, 1e-6)
    scale = np.sqrt(np.sum(np.square(norm_vec))) / np.sqrt(3.0)
    corrected = img_float * (scale / norm_vec)
    corrected = np.clip(corrected, 0, 255)

    # Gentle blend with original to preserve vital diagnostic redness and erythema
    blended = (1.0 - blend_ratio) * img_float + blend_ratio * corrected
    return np.clip(blended, 0, 255).astype(np.uint8)

def preprocess_clinical_image(rgb_image: np.ndarray, crop_to_lesion: bool = False, mask: Optional[np.ndarray] = None, apply_cc: bool = True) -> np.ndarray:
    """
    Prepares real-world clinical or dermoscopic images for inference:
    1. Independent gentle Color Constancy (if enabled).
    2. Independent soft ROI bounding-box crop around lesion with 25% context margin.
    """
    corrected = apply_color_constancy(rgb_image) if apply_cc else rgb_image
    if crop_to_lesion and mask is not None:
        H, W = corrected.shape[:2]
        m_resized = cv2.resize(mask, (W, H)) if mask.shape[:2] != (H, W) else mask
        ys, xs = np.where(m_resized >= 0.5)
        if len(xs) > 20 and len(ys) > 20:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            bw, bh = x2 - x1, y2 - y1
            # Only crop if bounding box isn't tiny noise or already the whole image
            if 0.08 * W < bw < 0.90 * W and 0.08 * H < bh < 0.90 * H:
                pad_x = int(0.25 * bw)
                pad_y = int(0.25 * bh)
                cx1 = max(0, x1 - pad_x)
                cy1 = max(0, y1 - pad_y)
                cx2 = min(W, x2 + pad_x)
                cy2 = min(H, y2 + pad_y)
                corrected = corrected[cy1:cy2, cx1:cx2]
    return corrected

def get_train_transforms(
    img_size: Tuple[int, int] = (224, 224),
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> A.Compose:
    """Returns training augmentation pipeline with domain-generalization transforms."""
    return A.Compose([
        A.RandomResizedCrop(height=img_size[0], width=img_size[1], scale=(0.68, 1.0), ratio=(0.85, 1.15), p=0.65),
        A.Resize(height=img_size[0], width=img_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.12, scale_limit=0.20, rotate_limit=45, p=0.6, border_mode=cv2.BORDER_REFLECT_101),
        A.OneOf([
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
        ], p=0.65),
        A.GaussianBlur(blur_limit=(3, 5), p=0.20),
        A.CoarseDropout(max_holes=6, max_height=16, max_width=16, p=0.25),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

def get_val_transforms(
    img_size: Tuple[int, int] = (224, 224),
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> A.Compose:
    """Returns validation/testing deterministic transformation pipeline."""
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
