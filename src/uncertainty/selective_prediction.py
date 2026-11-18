"""
Uncertainty Quantification, Top-1/Top-2 Margin, Top-3 Capture Rate & Selective Prediction
Implements separate uncertainty measures distinct from Top-3 ranking (Sections 10, 11, 12, 22):
- Maximum predicted probability (P_top1)
- Top-1 vs Top-2 probability margin (Margin_12 = P_top1 - P_top2)
- Predictive entropy H(p) = -sum p_i log(p_i)
- TOP-3 capture rate
- Selective prediction coverage-risk curve
- Validation-justified specialist review flag ("High Diagnostic Uncertainty — Specialist Review Recommended")
"""

from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score


def compute_pointwise_uncertainty(probs: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    """
    Computes P_top1, Margin_12, Predictive Entropy H(p), and Top-3 differential output
    for a single probability vector (num_classes,).
    """
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(1e-8, np.sum(p))
    sorted_idx = np.argsort(p)[::-1]

    p_top1 = float(p[sorted_idx[0]])
    p_top2 = float(p[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0
    margin_12 = float(p_top1 - p_top2)
    entropy = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
    max_entropy = float(np.log(len(p)))
    normalized_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0

    top1 = {
        "rank": 1,
        "class_code": class_names[sorted_idx[0]],
        "probability": round(p_top1, 4),
    }
    top3 = [
        {
            "rank": rank_idx + 1,
            "class_code": class_names[i],
            "probability": round(float(p[i]), 4),
        }
        for rank_idx, i in enumerate(sorted_idx[:3])
    ]

    return {
        "p_top1": round(p_top1, 4),
        "p_top2": round(p_top2, 4),
        "margin_12": round(margin_12, 4),
        "predictive_entropy": round(entropy, 4),
        "normalized_entropy": round(normalized_entropy, 4),
        "top1": top1,
        "top3": top3,
    }


def compute_top_k_capture_rate(probs: np.ndarray, labels: np.ndarray, k: int = 3) -> float:
    """
    Computes the fraction of evaluation samples where the ground-truth class appears
    within the model's top-k highest-probability predictions.
    """
    if len(labels) == 0:
        return 0.0
    top_k_preds = np.argsort(probs, axis=-1)[:, -k:]
    captured = [labels[i] in top_k_preds[i] for i in range(len(labels))]
    return float(np.mean(captured))


def compute_coverage_risk_curve(
    probs: np.ndarray,
    labels: np.ndarray,
    coverages: List[float] = None,
) -> List[Dict[str, float]]:
    """
    Evaluates model selective prediction performance as increasingly uncertain cases
    (lowest P_top1 / smallest margin) are rejected and referred for specialist review.
    """
    if coverages is None:
        coverages = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50]

    p_top1 = np.max(probs, axis=-1)
    sorted_order = np.argsort(p_top1)[::-1]  # Most confident first
    y_pred = np.argmax(probs, axis=-1)
    n_total = len(labels)

    curve = []
    for cov in coverages:
        k = max(1, int(round(cov * n_total)))
        retained_idx = sorted_order[:k]
        ret_true = labels[retained_idx]
        ret_pred = y_pred[retained_idx]

        acc = float(np.mean(ret_true == ret_pred))
        risk = float(1.0 - acc)
        macro_f1 = float(f1_score(ret_true, ret_pred, average="macro", zero_division=0))
        bal_acc = float(balanced_accuracy_score(ret_true, ret_pred))
        threshold = float(p_top1[retained_idx[-1]])

        curve.append({
            "coverage": round(float(k / n_total), 4),
            "rejected_fraction": round(float(1.0 - k / n_total), 4),
            "confidence_threshold": round(threshold, 4),
            "selective_risk": round(risk, 4),
            "retained_accuracy": round(acc, 4),
            "retained_balanced_accuracy": round(bal_acc, 4),
            "retained_macro_f1": round(macro_f1, 4),
        })
    return curve


def evaluate_specialist_review_flag(
    p_top1: float,
    margin_12: float,
    entropy: float,
    epistemic_var: float = 0.0,
    conf_threshold: float = 0.48,
    margin_threshold: float = 0.15,
    entropy_threshold: float = 1.45,
) -> Dict[str, Any]:
    """
    Validation-calibrated research review-flag policy (Section 11):
    Never claims automatic biopsy or definitive diagnosis; outputs
    'High Diagnostic Uncertainty — Specialist Review Recommended' when triggered.
    """
    reasons = []
    if p_top1 < conf_threshold:
        reasons.append(f"Top-1 probability ({p_top1:.2f}) is below validation-derived threshold ({conf_threshold:.2f})")
    if margin_12 < margin_threshold:
        reasons.append(f"Top-1/Top-2 margin ({margin_12:.2f}) indicates close competing differential candidates (< {margin_threshold:.2f})")
    if entropy > entropy_threshold:
        reasons.append(f"Predictive entropy ({entropy:.2f} nats) exceeds threshold ({entropy_threshold:.2f} nats)")
    if epistemic_var > 0.04:
        reasons.append(f"MC Dropout epistemic variance ({epistemic_var:.4f}) is elevated")

    triggered = len(reasons) > 0
    return {
        "review_recommended": triggered,
        "status_label": (
            "High Diagnostic Uncertainty — Specialist Review Recommended."
            if triggered
            else "Within Calibrated Research Confidence Threshold — Standard Specialist Verification Advised."
        ),
        "triggers": reasons if triggered else ["All uncertainty indicators within validation-calibrated operating bounds."],
        "disclaimer": "Research Decision Support Prototype — Not for Unsupervised Diagnostic Use.",
    }
