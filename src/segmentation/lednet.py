"""
Hybrid LEDNet + Swin-UMamba Lesion Segmentation Network — Stage 1
Combines Swin-UMamba hierarchical encoder-decoder with Difference Analysis Module (DAM)
and Edge Guidance Module (EGM) (Naeem et al., Scientific Reports, 2026).
"""

from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .swin_umamba import ConvBlock, DecoderBlock
from .mamba_fallback import BidirectionalMambaBlock
from .dam import DifferenceAnalysisModule
from .egm import EdgeGuidanceModule


class HybridLEDNetSwinUMamba(nn.Module):
    """
    Full Stage-1 Hybrid LEDNet + Swin-UMamba Architecture:
    - Hierarchical encoder with Difference Analysis Modules (DAM) + ConvLSTM state propagation
    - Bidirectional Selective State Space (SS2D / Mamba) bottleneck
    - U-shaped multi-scale decoder
    - Edge Guidance Module (EGM) producing boundary edge logits and change-map logits
    """
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        embed_dims: List[int] = [64, 128, 256, 512],
    ):
        super().__init__()
        self.embed_dims = embed_dims

        # Encoder stages
        self.enc1 = ConvBlock(in_channels, embed_dims[0])
        self.down1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(embed_dims[0], embed_dims[1])
        self.down2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(embed_dims[1], embed_dims[2])
        self.down3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(embed_dims[2], embed_dims[3])
        self.down4 = nn.MaxPool2d(2)

        # Difference Analysis Modules (DAM) across encoder scales
        self.dam4 = DifferenceAnalysisModule(embed_dims[3])
        self.dam3 = DifferenceAnalysisModule(embed_dims[2])
        self.dam2 = DifferenceAnalysisModule(embed_dims[1])
        self.dam1 = DifferenceAnalysisModule(embed_dims[0])

        # Bottleneck Mamba SSM
        self.bottleneck_conv = ConvBlock(embed_dims[3], embed_dims[3])
        self.mamba_bottleneck = BidirectionalMambaBlock(d_model=embed_dims[3])

        # Decoder stages
        self.dec4 = DecoderBlock(embed_dims[3], embed_dims[3], embed_dims[2])
        self.dec3 = DecoderBlock(embed_dims[2], embed_dims[2], embed_dims[1])
        self.dec2 = DecoderBlock(embed_dims[1], embed_dims[1], embed_dims[0])
        self.dec1 = DecoderBlock(embed_dims[0], embed_dims[0], embed_dims[0])

        # Edge Guidance Module (EGM)
        self.egm = EdgeGuidanceModule(fine_channels=embed_dims[0], deep_channels=embed_dims[2])

        # Final segmentation head
        self.seg_head = nn.Conv2d(embed_dims[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s1 = self.enc1(x)
        s2 = self.enc2(self.down1(s1))
        s3 = self.enc3(self.down2(s2))
        s4 = self.enc4(self.down3(s3))
        p4 = self.down4(s4)

        # Bottleneck Mamba
        b = self.bottleneck_conv(p4)
        B, C, Hb, Wb = b.shape
        b_mamba = self.mamba_bottleneck(b.flatten(2).transpose(1, 2))
        b = b_mamba.transpose(1, 2).reshape(B, C, Hb, Wb)

        # Coarse-to-fine DAM refinement on skip connections
        r4, _, _ = self.dam4(s4)
        r3, _, _ = self.dam3(s3)
        r2, _, _ = self.dam2(s2)
        r1, diff1, _ = self.dam1(s1)

        # Decoder
        d4 = self.dec4(b, r4)
        d3 = self.dec3(d4, r3)
        d2 = self.dec2(d3, r2)
        d1 = self.dec1(d2, r1)

        # Edge Guidance Module
        edge_guided_feat, edge_logits, change_logits = self.egm(d1, d4)
        mask_logits = self.seg_head(edge_guided_feat)

        return {
            "mask_logits": mask_logits,
            "mask_probs": torch.sigmoid(mask_logits),
            "edge_logits": edge_logits,
            "edge_probs": torch.sigmoid(edge_logits),
            "change_logits": change_logits,
            "change_probs": torch.sigmoid(change_logits),
            "diff_map": diff1.mean(dim=1, keepdim=True),
        }
