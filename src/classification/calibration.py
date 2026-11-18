"""
Probability Calibration & Reliability Evaluation — Stage 5
Implements Validation-Derived Temperature Scaling, Expected Calibration Error (ECE),
Multiclass Brier Score, and Reliability Diagram Binning.
Calibration parameters are strictly learned on validation data, never on test data.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """
    Post-hoc Temperature Scaling (Guo et al., ICML 2017).
    Learns a single scalar temperature T > 0 on validation logits by minimizing NLL.
    """
    def __init__(self, init_temperature: float = 1.35):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1, dtype=torch.float32) * init_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.clamp(self.temperature, min=0.05, max=10.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 50) -> float:
        """
        Fits temperature parameter T using L-BFGS on validation logits and ground-truth labels.
        """
        device = val_logits.device
        self.to(device)
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.05, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            scaled = self.forward(val_logits)
            loss = nll_criterion(scaled, val_labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.temperature.clamp_(0.05, 10.0)
        return float(self.temperature.item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    Computes Expected Calibration Error (ECE) across n_bins equal-width confidence intervals.
    """
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray, num_classes: int = 7) -> float:
    """
    Computes Multiclass Brier Score: mean squared error between predicted probability vector
    and one-hot ground-truth indicator.
    """
    if len(labels) == 0:
        return 0.0
    one_hot = np.eye(num_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))


def compute_reliability_diagram_data(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Computes reliability diagram bin centers, empirical accuracies, mean confidences, and counts.
    """
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        low, high = float(bin_edges[i]), float(bin_edges[i + 1])
        in_bin = (confidences > low) & (confidences <= high) if i > 0 else (confidences >= low) & (confidences <= high)
        count = int(np.sum(in_bin))
        acc = float(np.mean(accuracies[in_bin])) if count > 0 else 0.0
        conf = float(np.mean(confidences[in_bin])) if count > 0 else 0.5 * (low + high)
        bins.append({
            "bin_range": f"{low:.1f}-{high:.1f}",
            "bin_center": round(0.5 * (low + high), 2),
            "empirical_accuracy": round(acc, 4),
            "mean_confidence": round(conf, 4),
            "count": count,
        })

    return {
        "ece": round(compute_ece(probs, labels, n_bins=n_bins), 4),
        "brier_score": round(compute_brier_score(probs, labels, num_classes=probs.shape[-1]), 4),
        "bins": bins,
    }
