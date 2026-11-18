"""
Cross-Attention Fusion Module — Skin Cancer CDSS
Fuses Global Context (Swin Transformer Query) with Local Morphological Details (ConvNeXt Key/Value).
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttentionFusion(nn.Module):
    """
    Multi-Head Cross-Attention mechanism:
    Q: Projected from Global Swin features
    K, V: Projected from Local ConvNeXt features
    """
    def __init__(
        self,
        swin_dim: int = 768,
        convnext_dim: int = 768,
        embed_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # Projections to common embedding space
        self.q_proj = nn.Linear(swin_dim, embed_dim)
        self.k_proj = nn.Linear(convnext_dim, embed_dim)
        self.v_proj = nn.Linear(convnext_dim, embed_dim)

        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, swin_feat: torch.Tensor, convnext_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            swin_feat: (Batch, swin_dim) or (Batch, Seq_Q, swin_dim)
            convnext_feat: (Batch, convnext_dim) or (Batch, Seq_KV, convnext_dim)
        Returns:
            fused: (Batch, embed_dim)
        """
        # Ensure sequence dimension exists (Batch, 1, Dim) if vectors passed
        if swin_feat.ndim == 2:
            swin_feat = swin_feat.unsqueeze(1)
        if convnext_feat.ndim == 2:
            convnext_feat = convnext_feat.unsqueeze(1)

        q = self.q_proj(swin_feat)
        k = self.k_proj(convnext_feat)
        v = self.v_proj(convnext_feat)

        attn_out, _ = self.mha(query=q, key=k, value=v)
        fused = self.norm(q + self.dropout(attn_out))
        out = self.out_proj(fused)

        # Global average pool if multi-token sequence
        if out.shape[1] > 1:
            out = out.mean(dim=1)
        else:
            out = out.squeeze(1)

        return out
