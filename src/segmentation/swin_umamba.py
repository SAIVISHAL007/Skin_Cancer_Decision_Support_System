"""
Swin-UMamba Segmentation Architecture — Skin Cancer CDSS
Hierarchical Vision Mamba / Swin U-Net with Bidirectional SSM Bottleneck
and Edge-Guided Multi-Scale Feature Aggregation for Dermoscopy Lesion Delineation.
"""

from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba_fallback import BidirectionalMambaBlock

class ConvBlock(nn.Module):
    """Standard Conv-BatchNorm-GELU block."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class DecoderBlock(nn.Module):
    """Upsampling decoder block with skip-connection concatenation."""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        # Pad if needed due to odd dimensions
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class SwinUMamba(nn.Module):
    """
    Swin-UMamba: Hybrid Mamba-CNN/Transformer U-Net for Skin Lesion Boundary Segmentation.
    Features:
    - Multi-scale hierarchical encoder stages
    - Bidirectional Selective State Space (Mamba SSM) bottleneck for linear-complexity global context
    - Skip-connected decoder with edge supervision head
    """
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        embed_dims: List[int] = [64, 128, 256, 512],
    ):
        super().__init__()
        self.embed_dims = embed_dims

        # --- Encoder Stages ---
        self.enc1 = ConvBlock(in_channels, embed_dims[0])
        self.down1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(embed_dims[0], embed_dims[1])
        self.down2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(embed_dims[1], embed_dims[2])
        self.down3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(embed_dims[2], embed_dims[3])
        self.down4 = nn.MaxPool2d(2)

        # --- Bottleneck: Bidirectional Mamba SSM ---
        self.bottleneck_conv = ConvBlock(embed_dims[3], embed_dims[3])
        self.mamba_bottleneck = BidirectionalMambaBlock(d_model=embed_dims[3])

        # --- Decoder Stages ---
        self.dec4 = DecoderBlock(embed_dims[3], embed_dims[3], embed_dims[2])
        self.dec3 = DecoderBlock(embed_dims[2], embed_dims[2], embed_dims[1])
        self.dec2 = DecoderBlock(embed_dims[1], embed_dims[1], embed_dims[0])
        self.dec1 = DecoderBlock(embed_dims[0], embed_dims[0], embed_dims[0])

        # --- Segmentation Head ---
        self.final_head = nn.Conv2d(embed_dims[0], num_classes, kernel_size=1)

        # --- Auxiliary Edge Guidance Head ---
        self.edge_head = nn.Conv2d(embed_dims[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            mask_logits: (batch, num_classes, H, W)
            edge_logits: (batch, 1, H, W)
        """
        # Encoder
        s1 = self.enc1(x)               # (B, 64, H, W)
        p1 = self.down1(s1)

        s2 = self.enc2(p1)              # (B, 128, H/2, W/2)
        p2 = self.down2(s2)

        s3 = self.enc3(p2)              # (B, 256, H/4, W/4)
        p3 = self.down3(s3)

        s4 = self.enc4(p3)              # (B, 512, H/8, W/8)
        p4 = self.down4(s4)             # (B, 512, H/16, W/16)

        # Bottleneck with Mamba SSM
        b = self.bottleneck_conv(p4)
        B, C, H_b, W_b = b.shape
        b_flat = b.flatten(2).transpose(1, 2)  # (B, H_b * W_b, C)
        b_mamba = self.mamba_bottleneck(b_flat)
        b = b_mamba.transpose(1, 2).reshape(B, C, H_b, W_b)

        # Decoder with Skip Connections
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        mask_logits = self.final_head(d1)
        edge_logits = self.edge_head(d1)

        return mask_logits, edge_logits
