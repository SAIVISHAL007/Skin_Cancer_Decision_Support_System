"""
Edge Guidance Module (EGM) — Stage 1 Lesion Segmentation
Implements boundary supervision, edge estimation branch, change-map generation branch,
and the edge-driven loss L_EGM = alpha * L_edge + beta * L_change
(Naeem et al., Scientific Reports, 2026, DOI: 10.1038/s41598-026-38056-y).
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeGuidanceModule(nn.Module):
    """
    Edge Guidance Module (EGM):
    Combines fine shallow features and semantic deep features to explicitly estimate:
    1. Lesion boundary / edge map (edge_logits)
    2. Foreground-to-background transition change map (change_logits)
    3. Edge-modulated feature representation for the segmentation head
    """
    def __init__(self, fine_channels: int = 64, deep_channels: int = 256):
        super().__init__()
        self.fine_conv = nn.Sequential(
            nn.Conv2d(fine_channels, fine_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fine_channels),
            nn.GELU(),
        )
        self.deep_proj = nn.Sequential(
            nn.Conv2d(deep_channels, fine_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(fine_channels),
            nn.GELU(),
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(fine_channels * 2, fine_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fine_channels),
            nn.GELU(),
        )
        # Edge estimation branch
        self.edge_branch = nn.Conv2d(fine_channels, 1, kernel_size=1)
        # Change-map generation branch
        self.change_branch = nn.Sequential(
            nn.Conv2d(fine_channels, fine_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fine_channels // 2),
            nn.GELU(),
            nn.Conv2d(fine_channels // 2, 1, kernel_size=1),
        )

    def forward(
        self,
        fine_feat: torch.Tensor,
        deep_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            fine_feat: (B, C_fine, H, W) high-resolution shallow decoder/encoder features
            deep_feat: (B, C_deep, H_d, W_d) semantic features
        Returns:
            edge_guided_feat: (B, C_fine, H, W)
            edge_logits: (B, 1, H, W)
            change_logits: (B, 1, H, W)
        """
        f_fine = self.fine_conv(fine_feat)
        f_deep = self.deep_proj(deep_feat)
        if f_deep.shape[-2:] != f_fine.shape[-2:]:
            f_deep = F.interpolate(f_deep, size=f_fine.shape[-2:], mode="bilinear", align_corners=False)

        fused = self.fusion_conv(torch.cat([f_fine, f_deep], dim=1))
        edge_logits = self.edge_branch(fused)
        change_logits = self.change_branch(fused)

        edge_attn = torch.sigmoid(edge_logits)
        edge_guided_feat = fine_feat * (1.0 + edge_attn) + fused
        return edge_guided_feat, edge_logits, change_logits


class EGMLoss(nn.Module):
    """
    Edge-Driven Loss according to the base paper methodology:
        L_EGM = alpha * L_edge + beta * L_change
    where L_edge supervises the lesion boundary and L_change supervises the transition/change map.
    """
    def __init__(self, alpha: float = 1.0, beta: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def extract_target_edge(self, mask: torch.Tensor) -> torch.Tensor:
        pad_m = F.pad(mask.float(), (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(pad_m, self.sobel_x)
        gy = F.conv2d(pad_m, self.sobel_y)
        grad = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return (grad > 0.25).float()

    def forward(
        self,
        edge_logits: torch.Tensor,
        change_logits: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        target_mask = target_mask.float()
        target_edge = self.extract_target_edge(target_mask)

        l_edge = F.binary_cross_entropy_with_logits(edge_logits, target_edge)
        l_change = F.binary_cross_entropy_with_logits(change_logits, target_mask)
        total = self.alpha * l_edge + self.beta * l_change
        return {
            "loss_egm": total,
            "loss_edge": l_edge,
            "loss_change": l_change,
        }
