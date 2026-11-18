"""
Unit Tests for Phase 3 Model Architecture and Fusion — Skin Cancer CDSS
"""

import pytest
import torch

from src.fusion.metadata_mlp import MetadataMLP
from src.fusion.cross_attention import CrossAttentionFusion
from src.fusion.multi_modal_fusion import MultiModalFusion
from src.classification.losses import FocalLoss, CostSensitiveLoss
from src.classification.model import SkinCancerCDSSModel

def test_metadata_mlp():
    mlp = MetadataMLP(input_dim=18, output_dim=32)
    meta = torch.randn(4, 18)
    out = mlp(meta)
    assert out.shape == (4, 32)

def test_cross_attention_fusion():
    fusion = CrossAttentionFusion(swin_dim=64, convnext_dim=64, embed_dim=128, num_heads=4)
    swin = torch.randn(4, 64)
    conv = torch.randn(4, 64)
    out = fusion(swin, conv)
    assert out.shape == (4, 128)

def test_multi_modal_fusion():
    fusion = MultiModalFusion(
        swin_dim=64,
        convnext_dim=64,
        visual_embed_dim=128,
        metadata_dim=18,
        metadata_embed_dim=32,
        use_cross_attention=True,
    )
    swin = torch.randn(4, 64)
    conv = torch.randn(4, 64)
    meta = torch.randn(4, 18)
    out = fusion(swin, conv, meta)
    assert out.shape == (4, 128 + 32)

def test_classification_losses():
    logits = torch.randn(4, 7, requires_grad=True)
    targets = torch.tensor([0, 4, 1, 5], dtype=torch.long)

    focal = FocalLoss(gamma=2.0)
    l_focal = focal(logits, targets)
    assert l_focal.item() >= 0.0

    cost = CostSensitiveLoss()
    l_cost = cost(logits, targets)
    assert l_cost.item() >= 0.0

def test_unified_model_forward():
    # Instantiate with pretrained=False for fast CPU/GPU unit test
    model = SkinCancerCDSSModel(num_classes=7, pretrained=False, enable_segmentation=True)
    images = torch.randn(2, 3, 224, 224)
    metadata = torch.randn(2, 18)

    outputs = model(images, metadata)
    assert "logits" in outputs
    assert "probs" in outputs
    assert "mask_logits" in outputs
    assert outputs["logits"].shape == (2, 7)
    assert outputs["probs"].shape == (2, 7)
    assert outputs["mask_logits"].shape == (2, 1, 256, 256)
