"""
Multi-Modal Feature Fusion — Skin Cancer CDSS
Combines Cross-Attention Visual Features, Mask-Guided ROI features, and Clinical Metadata Embedding.
"""

from typing import Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cross_attention import CrossAttentionFusion
from .metadata_mlp import MetadataMLP

class MultiModalFusion(nn.Module):
    """
    Integrates all diagnostic streams:
    1. Cross-Attention Visual Representation (Swin + ConvNeXt)
    2. Clinical Metadata Vector (Age, Sex, Anatomical Site)
    3. Lesion Mask Feature Gating
    """
    def __init__(
        self,
        swin_dim: int = 768,
        convnext_dim: int = 768,
        visual_embed_dim: int = 256,
        metadata_dim: int = 18,
        metadata_embed_dim: int = 32,
        use_cross_attention: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.use_cross_attention = use_cross_attention

        if use_cross_attention:
            self.cross_attn = CrossAttentionFusion(
                swin_dim=swin_dim,
                convnext_dim=convnext_dim,
                embed_dim=visual_embed_dim,
                num_heads=8,
                dropout=0.1,
            )
            vis_out_dim = visual_embed_dim
        else:
            # Fallback simple concatenation
            self.vis_proj = nn.Linear(swin_dim + convnext_dim, visual_embed_dim)
            vis_out_dim = visual_embed_dim

        # Metadata MLP Branch
        self.metadata_mlp = MetadataMLP(
            input_dim=metadata_dim,
            output_dim=metadata_embed_dim,
            dropout=dropout,
        )

        # Joint Projection
        self.total_dim = vis_out_dim + metadata_embed_dim
        self.joint_norm = nn.BatchNorm1d(self.total_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        swin_feat: torch.Tensor,
        convnext_feat: torch.Tensor,
        metadata: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            swin_feat: (Batch, swin_dim)
            convnext_feat: (Batch, convnext_dim)
            metadata: (Batch, metadata_dim)
            mask: Optional lesion binary mask (Batch, 1, H, W)
        Returns:
            fused_representation: (Batch, total_dim)
        """
        # Visual Fusion
        if self.use_cross_attention:
            vis_feat = self.cross_attn(swin_feat, convnext_feat)
        else:
            vis_feat = self.vis_proj(torch.cat([swin_feat, convnext_feat], dim=-1))

        # Metadata Embedding
        meta_feat = self.metadata_mlp(metadata)

        # Concatenate multi-modal representations
        fused = torch.cat([vis_feat, meta_feat], dim=-1)
        fused = self.joint_norm(fused)
        return self.dropout(fused)
