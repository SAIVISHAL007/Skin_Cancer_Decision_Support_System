"""
Baseline U-Net Architecture — Skin Cancer CDSS
Reference CNN U-Net architecture for empirical ablation and benchmark comparison.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
from .swin_umamba import ConvBlock, DecoderBlock

class UNet(nn.Module):
    """
    Standard U-Net baseline for 2D medical lesion segmentation.
    Ronneberger et al., 2015.
    """
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        features: List[int] = [64, 128, 256, 512],
    ):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, features[0])
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(features[0], features[1])
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(features[1], features[2])
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(features[2], features[3])
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(features[3], features[3] * 2)

        self.dec4 = DecoderBlock(features[3] * 2, features[3], features[3])
        self.dec3 = DecoderBlock(features[3], features[2], features[2])
        self.dec2 = DecoderBlock(features[2], features[1], features[1])
        self.dec1 = DecoderBlock(features[1], features[0], features[0])

        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        p1 = self.pool1(s1)

        s2 = self.enc2(p1)
        p2 = self.pool2(s2)

        s3 = self.enc3(p2)
        p3 = self.pool3(s3)

        s4 = self.enc4(p3)
        p4 = self.pool4(s4)

        b = self.bottleneck(p4)

        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.final_conv(d1)
