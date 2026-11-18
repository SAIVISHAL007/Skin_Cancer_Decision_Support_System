"""
Clinical Abstention & Deferral Mechanism — Skin Cancer CDSS
Triggers clinical referral when uncertainty exceeds decision-safety thresholds.
"""

from typing import Dict, Any
import torch

class ClinicalAbstainPolicy:
    """
    Abstention policy: If epistemic variance or entropy exceeds safe clinical limits,
    or maximum confidence falls below threshold, flag case for immediate biopsy / expert review.
    """
    def __init__(
        self,
        min_confidence_threshold: float = 0.65,
        max_epistemic_threshold: float = 0.035,
        max_entropy_threshold: float = 1.20,
    ):
        self.min_confidence_threshold = min_confidence_threshold
        self.max_epistemic_threshold = max_epistemic_threshold
        self.max_entropy_threshold = max_entropy_threshold

    def evaluate(self, uncertainty_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Evaluates single sample or batch for referral.
        """
        conf = uncertainty_dict["confidence"]
        epistemic = uncertainty_dict["epistemic_uncertainty"]
        entropy = uncertainty_dict["aleatoric_uncertainty"]

        # Referral triggers
        low_conf = conf < self.min_confidence_threshold
        high_epistemic = epistemic > self.max_epistemic_threshold
        high_entropy = entropy > self.max_entropy_threshold

        defer = low_conf | high_epistemic | high_entropy

        reasons = []
        for i in range(len(conf)):
            r = []
            if low_conf[i].item():
                r.append(f"Confidence {conf[i].item():.2f} below threshold {self.min_confidence_threshold}")
            if high_epistemic[i].item():
                r.append(f"Model uncertainty (variance {epistemic[i].item():.4f}) exceeds threshold {self.max_epistemic_threshold}")
            if high_entropy[i].item():
                r.append(f"Entropy {entropy[i].item():.2f} exceeds threshold {self.max_entropy_threshold}")
            reasons.append("; ".join(r) if r else "Within safe clinical operating bounds")

        return {
            "defer_to_specialist": defer,
            "reasons": reasons,
            "low_confidence_flag": low_conf,
            "high_epistemic_flag": high_epistemic,
            "high_entropy_flag": high_entropy,
        }
