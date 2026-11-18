"""
Segmentation Evaluation Metrics — Skin Cancer CDSS
Computes Dice Coefficient, IoU (Jaccard Index), Sensitivity, Specificity, and Pixel Accuracy.
"""

from typing import Dict
import torch
import numpy as np

def compute_segmentation_metrics(
    pred_mask: torch.Tensor,
    target_mask: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """
    Computes binary segmentation metrics.
    
    Args:
        pred_mask: Predicted probabilities or logits tensor of shape (B, 1, H, W) or (B, H, W)
        target_mask: Ground truth binary mask tensor of shape (B, 1, H, W) or (B, H, W)
        threshold: Threshold to binarize predicted probabilities
        smooth: Smoothing constant to avoid division by zero
    """
    if pred_mask.is_floating_point() and (pred_mask.min() < 0 or pred_mask.max() > 1):
        pred_probs = torch.sigmoid(pred_mask)
    else:
        pred_probs = pred_mask

    pred_bin = (pred_probs >= threshold).float()
    target_bin = (target_mask >= 0.5).float()

    pred_flat = pred_bin.view(-1)
    target_flat = target_bin.view(-1)

    tp = (pred_flat * target_flat).sum().item()
    fp = (pred_flat * (1.0 - target_flat)).sum().item()
    fn = ((1.0 - pred_flat) * target_flat).sum().item()
    tn = ((1.0 - pred_flat) * (1.0 - target_flat)).sum().item()

    dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    sensitivity = (tp + smooth) / (tp + fn + smooth)
    specificity = (tn + smooth) / (tn + fp + smooth)
    accuracy = (tp + tn) / (tp + tn + fp + fn + smooth)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "pixel_accuracy": float(accuracy),
    }
