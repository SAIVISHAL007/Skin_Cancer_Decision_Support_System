"""
Difference Analysis Module (DAM) — Stage 1 Lesion Segmentation
Implements coarse-to-fine feature difference modeling, ConvLSTM spatial state refinement,
and dynamic feature weighting as formulated in the LEDNet + Swin-UMamba hybrid architecture
(Naeem et al., Scientific Reports, 2026, DOI: 10.1038/s41598-026-38056-y).
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMCell2D(nn.Module):
    """
    2D Convolutional LSTM cell for coarse-to-fine multi-scale feature difference refinement.
    """
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.gates = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels, kernel_size=kernel_size, padding=padding, bias=True)

    def forward(self, x: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state
        if h_prev.shape[-2:] != x.shape[-2:]:
            h_prev = F.interpolate(h_prev, size=x.shape[-2:], mode="bilinear", align_corners=False)
            c_prev = F.interpolate(c_prev, size=x.shape[-2:], mode="bilinear", align_corners=False)
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.gates(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class DifferenceAnalysisModule(nn.Module):
    """
    Difference Analysis Module (DAM):
    Models foreground-vs-context feature differences across scales using:
    1. Siamese-style dual-branch contrast projection (local feature vs pooled context)
    2. Dynamic channel-spatial feature weighting
    3. ConvLSTM coarse-to-fine recurrent state refinement
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.local_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.context_proj = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=1, padding=2),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        # Dynamic feature weighting (channel + spatial attention on feature difference)
        self.dynamic_weight = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.conv_lstm = ConvLSTMCell2D(in_channels=channels, hidden_channels=channels)
        self.out_norm = nn.BatchNorm2d(channels)

    def forward(
        self,
        feat: torch.Tensor,
        prev_state: Tuple[torch.Tensor, torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            feat: (B, C, H, W) encoder feature map
            prev_state: Optional (h, c) state from coarser scale
        Returns:
            refined_feat: (B, C, H, W)
            diff_map: (B, C, H, W) foreground-background difference representation
            next_state: (h, c) for finer scale
        """
        f_local = self.local_proj(feat)
        f_ctx = self.context_proj(feat)
        diff = torch.abs(f_local - f_ctx)

        weights = self.dynamic_weight(torch.cat([f_local, diff], dim=1))
        weighted_diff = f_local * weights + diff * (1.0 - weights)

        if prev_state is None:
            B, C, H, W = feat.shape
            h0 = torch.zeros((B, C, H, W), dtype=feat.dtype, device=feat.device)
            c0 = torch.zeros((B, C, H, W), dtype=feat.dtype, device=feat.device)
            prev_state = (h0, c0)

        h_next, c_next = self.conv_lstm(weighted_diff, prev_state)
        refined = self.out_norm(feat + h_next)
        return refined, diff, (h_next, c_next)
