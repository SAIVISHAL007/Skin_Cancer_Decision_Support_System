"""
Classification Head & Calibration Module — Skin Cancer CDSS
Features Multi-Layer Head with Dropout and Temperature Scaling Post-Hoc Calibration.
"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class ClassificationHead(nn.Module):
    """
    MLP Classification Head with Dropout for Monte Carlo Uncertainty Estimation.
    """
    def __init__(
        self,
        in_features: int = 288,
        hidden_dims: List[int] = [512, 256],
        num_classes: int = 7,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        curr_dim = in_features

        for h in hidden_dims:
            layers.extend([
                nn.Linear(curr_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            ])
            curr_dim = h

        layers.append(nn.Linear(curr_dim, num_classes))
        self.head = nn.Sequential(*layers)

        # Learnable Temperature Parameter for Calibration
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, features: torch.Tensor, apply_temperature: bool = True) -> torch.Tensor:
        logits = self.head(features)
        if apply_temperature:
            # Scaled logits
            temp = torch.clamp(self.temperature, min=0.1, max=10.0)
            return logits / temp
        return logits

    def enable_mc_dropout(self):
        """Forces dropout layers to stay active during inference for Monte Carlo Dropout."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()
