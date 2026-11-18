"""
Backbone Architecture Factory — Skin Cancer CDSS
Provides local (ConvNeXt) and global (Swin Transformer) feature extractors using timm.
"""

from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import timm

class ConvNeXtBackbone(nn.Module):
    """
    ConvNeXt Local Feature Extractor.
    Extracts high-resolution local spatial features (texture, pigment network, globules).
    """
    def __init__(self, variant: str = "convnext_tiny", pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(
            variant,
            pretrained=pretrained,
            num_classes=0,  # Return feature representation
            drop_path_rate=0.1,
        )
        self.feature_dim = self.model.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns pooled global feature vector: (B, feature_dim)."""
        return self.model(x)

    def forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
        """Returns spatial feature map: (B, C, H', W')."""
        return self.model.forward_features(x)

class SwinBackbone(nn.Module):
    """
    Swin Transformer Global Feature Extractor.
    Extracts hierarchical multi-scale global context via shifted window self-attention.
    """
    def __init__(self, variant: str = "swin_tiny_patch4_window7_224", pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(
            variant,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=0.1,
        )
        self.feature_dim = self.model.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns pooled global feature vector: (B, feature_dim)."""
        return self.model(x)

    def forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
        """Returns spatial feature map."""
        feat = self.model.forward_features(x)
        # Handle formats depending on timm Swin version (B, H, W, C or B, L, C)
        if feat.ndim == 3:
            B, L, C = feat.shape
            H = W = int(L ** 0.5)
            feat = feat.reshape(B, H, W, C).permute(0, 3, 1, 2)
        elif feat.ndim == 4 and feat.shape[-1] == self.feature_dim:
            feat = feat.permute(0, 3, 1, 2)
        return feat

def get_backbone(name: str = "convnext_tiny", pretrained: bool = True) -> nn.Module:
    """Factory helper to instantiate backbones."""
    if "convnext" in name.lower():
        return ConvNeXtBackbone(variant=name, pretrained=pretrained)
    elif "swin" in name.lower():
        return SwinBackbone(variant=name, pretrained=pretrained)
    else:
        # Standard CNN baseline (ResNet50 / DenseNet169)
        model = timm.create_model(name, pretrained=pretrained, num_classes=0)
        return model
