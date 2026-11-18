"""
Segmentation Loss Functions — Skin Cancer CDSS
Includes Dice Loss, Binary Cross-Entropy with Logits, and Combined Dice-BCE Loss with Edge Supervision.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.
    Computes Dice coefficient over the batch:
        Dice = (2 * |X n Y| + smooth) / (|X| + |Y| + smooth)
        Loss = 1 - Dice
    """
    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        cardinality = probs_flat.sum() + targets_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice

class CombinedDiceBCELoss(nn.Module):
    """
    Composite loss combining Binary Cross Entropy (BCE) and Dice Loss.
    Encourages both pixel-level accuracy and macroscopic boundary overlap.
    """
    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0, smooth: float = 1e-5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        dice = self.dice_loss(logits, targets)
        bce = self.bce_loss(logits, targets)
        return self.dice_weight * dice + self.bce_weight * bce

class EdgeAwareLoss(nn.Module):
    """
    Boundary/Edge-aware loss extracting Laplacian or Sobel edges from masks
    to penalize false predictions along delicate lesion boundaries.
    """
    def __init__(self, alpha: float = 1.0, beta: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.primary_loss = CombinedDiceBCELoss(dice_weight=1.0, bce_weight=1.0)

        # Sobel kernels for boundary extraction
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _extract_edges(self, x: torch.Tensor) -> torch.Tensor:
        pad_x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(pad_x, self.sobel_x)
        gy = F.conv2d(pad_x, self.sobel_y)
        edge = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return torch.clamp(edge, 0.0, 1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        prim = self.primary_loss(logits, targets)
        pred_probs = torch.sigmoid(logits)
        pred_edges = self._extract_edges(pred_probs)
        target_edges = self._extract_edges(targets.float())

        edge_loss = F.binary_cross_entropy(pred_edges, target_edges)
        return prim + self.alpha * edge_loss
