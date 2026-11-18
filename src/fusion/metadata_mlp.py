"""
Clinical Metadata MLP Branch — Skin Cancer CDSS
Encodes patient demographic (age, sex) and anatomic localization features into a dense embedding.
"""

from typing import List
import torch
import torch.nn as nn

class MetadataMLP(nn.Module):
    """
    Multi-Layer Perceptron for encoding multi-modal patient clinical data.
    Input dimension: 18 (1 continuous age + 3 one-hot sex + 14 one-hot localization)
    Output dimension: 32 dense embedding
    """
    def __init__(
        self,
        input_dim: int = 18,
        hidden_dims: List[int] = [64, 32],
        output_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers = []
        in_d = input_dim

        for h_d in hidden_dims:
            layers.extend([
                nn.Linear(in_d, h_d),
                nn.BatchNorm1d(h_d),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            ])
            in_d = h_d

        layers.append(nn.Linear(in_d, output_dim))
        layers.append(nn.BatchNorm1d(output_dim))
        layers.append(nn.ReLU(inplace=True))

        self.net = nn.Sequential(*layers)
        self.output_dim = output_dim

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        """
        Args:
            metadata: (Batch, input_dim) tensor
        Returns:
            embedding: (Batch, output_dim) tensor
        """
        return self.net(metadata)
