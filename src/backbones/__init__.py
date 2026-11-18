"""
Backbones package for Skin Cancer CDSS.
"""

from .factory import ConvNeXtBackbone, SwinBackbone, get_backbone

__all__ = [
    "ConvNeXtBackbone",
    "SwinBackbone",
    "get_backbone",
]
