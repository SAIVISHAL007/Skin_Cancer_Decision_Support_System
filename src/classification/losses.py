"""
Classification Loss Functions — Skin Cancer CDSS
Includes Class-Balanced Focal Loss and Clinical Cost-Sensitive Cross-Entropy.
"""

from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Multi-Class Focal Loss for imbalanced classification:
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Lin et al., 2017.
    """
    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: (Batch, Num_Classes)
        targets: (Batch,) with class indices
        """
        weight = self.weight
        if weight is not None and weight.device != logits.device:
            weight = weight.to(logits.device)
        ce_loss = F.cross_entropy(logits, targets, reduction="none", weight=weight)
        pt = torch.exp(-ce_loss)  # Probability of target class
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss

class CostSensitiveLoss(nn.Module):
    """
    Clinical Cost-Sensitive Loss.
    Applies asymmetric clinical penalty matrix C where misclassifying malignant
    lesions (melanoma, bcc, akiec) as benign carries significantly higher penalty.
    """
    def __init__(self, cost_matrix: Optional[torch.Tensor] = None, reduction: str = "mean"):
        super().__init__()
        # Default cost matrix: 7 classes ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
        # Melanoma (idx 4) false negative penalty is 5.0x
        if cost_matrix is None:
            # 7x7 matrix: C[true_label, pred_label]
            costs = torch.ones((7, 7), dtype=torch.float32)
            for i in range(7):
                costs[i, i] = 0.0  # Zero cost for correct prediction
            # Severe cost for missing Melanoma (true=mel, pred!=mel)
            costs[4, :] = 5.0
            costs[4, 4] = 0.0
            # Moderate cost for missing BCC or AKIEC
            costs[1, :] = 3.0
            costs[1, 1] = 0.0
            costs[0, :] = 3.0
            costs[0, 0] = 0.0
            self.register_buffer("cost_matrix", costs)
        else:
            self.register_buffer("cost_matrix", cost_matrix)

        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        batch_size = targets.size(0)

        # Ensure cost matrix is on the same device as targets/logits
        if self.cost_matrix.device != targets.device:
            self.cost_matrix = self.cost_matrix.to(targets.device)

        # Extract costs for the true targets: (Batch, Num_Classes)
        target_costs = self.cost_matrix[targets]

        # Expected risk: sum_j C(y_true, j) * p(y_pred=j)
        risk = (probs * target_costs).sum(dim=-1)

        # Standard cross entropy component for likelihood calibration
        ce = F.cross_entropy(logits, targets, reduction="none")
        total_loss = ce + risk

        if self.reduction == "mean":
            return total_loss.mean()
        return total_loss.sum()
