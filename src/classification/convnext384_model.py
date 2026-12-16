"""
Clean High-Resolution (384x384) Multimodal Classifier — Skin Cancer CDSS v3.0
Architecture:
  - Visual Backbone: ConvNeXt-Small (ImageNet-22k pretrained, native 384x384)
  - Metadata Encoder: 18-D clinical vector (age, sex, localization) -> 64-D MLP
  - Fusion & Head: LayerNorm + Concat(768 + 64) -> 384 -> num_classes
No synthetic pseudo-mask segmentation loss inside the backbone trunk.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

BACKBONE_NAME = "convnext_small.fb_in22k_ft_in1k_384"


class ConvNeXt384MultimodalModel(nn.Module):
    """Pure, high-resolution (384x384) multimodal skin lesion classifier."""

    def __init__(
        self,
        num_classes: int = 9,
        metadata_dim: int = 18,
        pretrained: bool = True,
        dropout: float = 0.30,
        backbone_name: str = BACKBONE_NAME,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone_name
        self.input_size = 384

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=0.20 if pretrained else 0.0,
        )
        vis_dim = int(self.backbone.num_features)

        self.meta_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(vis_dim + 64),
            nn.Dropout(dropout),
            nn.Linear(vis_dim + 64, 384),
            nn.GELU(),
            nn.Dropout(dropout * 0.67),
            nn.Linear(384, num_classes),
        )

        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
        apply_temperature: bool = True,
        return_segmentation: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del return_segmentation
        vis_feat = self.backbone(images)
        meta_feat = self.meta_encoder(metadata)
        fused = torch.cat([vis_feat, meta_feat], dim=-1)
        logits = self.head(fused)
        if apply_temperature:
            logits = logits / self.temperature.clamp(min=0.25, max=5.0)
        probs = F.softmax(logits, dim=-1)
        return {"logits": logits, "probs": probs, "features": vis_feat}

    @torch.no_grad()
    def predict_tta(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """8-view dihedral D4 TTA (4 flips x 2 90-deg rotations) at 384x384."""
        x90 = torch.rot90(images, k=1, dims=[2, 3])
        views = [
            images,
            torch.flip(images, dims=[3]),
            torch.flip(images, dims=[2]),
            torch.flip(images, dims=[2, 3]),
            x90,
            torch.flip(x90, dims=[3]),
            torch.flip(x90, dims=[2]),
            torch.flip(x90, dims=[2, 3]),
        ]
        prob_sum = None
        for v in views:
            out = self.forward(v, metadata, apply_temperature=True)
            prob_sum = out["probs"] if prob_sum is None else (prob_sum + out["probs"])
        assert prob_sum is not None
        probs = prob_sum / float(len(views))
        logits = torch.log(probs.clamp(min=1e-8))
        return {"probs": probs, "logits": logits}


class ConvNeXt384EnsembleModel(nn.Module):
    """
    Zero-leakage probability ensemble of two trained 384x384 ConvNeXt-Small checkpoints.
    Exposes .backbone -> primary.backbone so Grad-CAM/Score-CAM attach seamlessly.
    """

    def __init__(
        self,
        primary: ConvNeXt384MultimodalModel,
        secondary: ConvNeXt384MultimodalModel,
        w_primary: float = 0.55,
    ):
        super().__init__()
        self.primary = primary
        self.secondary = secondary
        self.w_primary = float(w_primary)
        self.w_secondary = 1.0 - self.w_primary
        self.num_classes = primary.num_classes
        self.input_size = 384
        self.backbone = primary.backbone

    def forward(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
        apply_temperature: bool = True,
        return_segmentation: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del return_segmentation
        o1 = self.primary(images, metadata, apply_temperature=apply_temperature)
        o2 = self.secondary(images, metadata, apply_temperature=apply_temperature)
        probs = self.w_primary * o1["probs"] + self.w_secondary * o2["probs"]
        logits = torch.log(probs.clamp(min=1e-8))
        return {"logits": logits, "probs": probs}

    @torch.no_grad()
    def predict_tta(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        t1 = self.primary.predict_tta(images, metadata)
        t2 = self.secondary.predict_tta(images, metadata)
        probs = self.w_primary * t1["probs"] + self.w_secondary * t2["probs"]
        logits = torch.log(probs.clamp(min=1e-8))
        return {"probs": probs, "logits": logits}
