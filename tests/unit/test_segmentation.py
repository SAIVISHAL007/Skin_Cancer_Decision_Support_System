"""
Unit Tests for Stage 1 (Segmentation: Hybrid LEDNet + Swin-UMamba, DAM, EGM)
and Stage 2 (Mask-Conditioned ROI Isolation & Empty-Mask Fallback) — Skin Cancer CDSS.
"""

import numpy as np
import pytest
import torch

from src.segmentation.swin_umamba import SwinUMamba
from src.segmentation.lednet import HybridLEDNetSwinUMamba
from src.segmentation.dam import DifferenceAnalysisModule
from src.segmentation.egm import EdgeGuidanceModule, EGMLoss
from src.segmentation.unet import UNet
from src.segmentation.losses import DiceLoss, CombinedDiceBCELoss, EdgeAwareLoss
from src.segmentation.metrics import compute_segmentation_metrics
from src.segmentation.roi import extract_mask_conditioned_roi
from src.data.transforms import preprocess_clinical_image


def test_swin_umamba_forward_pass():
    """Verifies output shape and gradient flow of SwinUMamba."""
    model = SwinUMamba(in_channels=3, num_classes=1, embed_dims=[16, 32, 64, 128])
    x = torch.randn(2, 3, 64, 64)
    mask_logits, edge_logits = model(x)

    assert mask_logits.shape == (2, 1, 64, 64)
    assert edge_logits.shape == (2, 1, 64, 64)

    loss = mask_logits.sum() + edge_logits.sum()
    loss.backward()
    assert model.enc1.conv[0].weight.grad is not None


def test_hybrid_lednet_swin_umamba_and_egm():
    """Verifies HybridLEDNetSwinUMamba with DAM, ConvLSTM, and EGM branches."""
    model = HybridLEDNetSwinUMamba(in_channels=3, num_classes=1, embed_dims=[16, 32, 64, 128])
    x = torch.randn(2, 3, 64, 64)
    out = model(x)

    assert out["mask_logits"].shape == (2, 1, 64, 64)
    assert out["edge_logits"].shape == (2, 1, 64, 64)
    assert out["change_logits"].shape == (2, 1, 64, 64)
    assert 0.0 <= float(out["mask_probs"].min()) <= float(out["mask_probs"].max()) <= 1.0

    egm_loss_fn = EGMLoss(alpha=1.0, beta=0.5)
    target = torch.randint(0, 2, (2, 1, 64, 64)).float()
    loss_dict = egm_loss_fn(out["edge_logits"], out["change_logits"], target)
    assert loss_dict["loss_egm"].item() >= 0.0


def test_roi_isolation_and_empty_mask_fallback():
    """Verifies Stage-2 ROI configurations ('raw', 'masked_full', 'crop') and empty-mask handling."""
    img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    valid_mask = np.zeros((128, 128), dtype=np.float32)
    valid_mask[32:96, 32:96] = 1.0

    for mode in ["raw", "masked_full", "crop"]:
        res = extract_mask_conditioned_roi(img, valid_mask, mode=mode, output_size=(224, 224))
        assert res["roi_image"].shape == (224, 224, 3)
        assert res["fallback_used"] is False
        assert 0.1 < res["lesion_area_ratio"] < 0.9

    # Edge case: completely empty mask -> must trigger safe central fallback without crashing
    empty_mask = np.zeros((128, 128), dtype=np.float32)
    res_empty = extract_mask_conditioned_roi(img, empty_mask, mode="crop", output_size=(224, 224))
    assert res_empty["fallback_used"] is True
    assert res_empty["roi_image"].shape == (224, 224, 3)

    # Verify preprocess_clinical_image color constancy + ROI crop
    proc = preprocess_clinical_image(img, crop_to_lesion=True, mask=valid_mask)
    assert proc.ndim == 3 and proc.shape[2] == 3


def test_unet_forward_pass():
    """Verifies output shape of classic UNet baseline."""
    model = UNet(in_channels=3, num_classes=1, features=[16, 32, 64, 128])
    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out.shape == (2, 1, 64, 64)


def test_segmentation_losses():
    """Verifies Dice, CombinedDiceBCE, and EdgeAware losses."""
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    targets = torch.randint(0, 2, (2, 1, 32, 32)).float()

    dice_fn = DiceLoss()
    assert dice_fn(logits, targets).item() >= 0.0

    comb_fn = CombinedDiceBCELoss()
    assert comb_fn(logits, targets).item() >= 0.0

    edge_fn = EdgeAwareLoss()
    assert edge_fn(logits, targets).item() >= 0.0


def test_segmentation_metrics():
    """Verifies metric computation."""
    preds = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    targets = torch.tensor([[1.0, 1.0], [0.0, 1.0]])

    metrics = compute_segmentation_metrics(preds, targets, threshold=0.5)
    assert "dice" in metrics
    assert "iou" in metrics
    assert "sensitivity" in metrics
    assert "specificity" in metrics
    assert "pixel_accuracy" in metrics
    assert 0.0 <= metrics["dice"] <= 1.0
