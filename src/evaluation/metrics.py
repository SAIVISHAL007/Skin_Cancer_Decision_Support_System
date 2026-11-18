"""
Comprehensive Research Evaluation Metrics — Skin Cancer CDSS
Computes Balanced Accuracy, Macro F1, Multi-Class ROC-AUC, Per-Class Sensitivity & Specificity,
and Clinical Melanoma Safety Metrics.
"""

from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from src.data.ham10000_dataset import CLASS_NAMES

def evaluate_classification_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """
    Computes rigorous clinical benchmark metrics.
    
    Args:
        y_true: (N,) Ground truth class indices [0..6]
        y_pred: (N,) Predicted class indices [0..6]
        y_probs: (N, 7) Predicted probabilities
        class_names: list of class names
    """
    # 1. Macro & Balanced Metrics
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # 2. Multi-Class ROC-AUC (One-vs-Rest)
    try:
        macro_auc = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
    except Exception:
        macro_auc = 0.0

    # 3. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    # 4. Per-Class Sensitivity (Recall) and Specificity
    per_class_metrics = {}
    for idx, name in enumerate(class_names):
        tp = cm[idx, idx]
        fn = cm[idx, :].sum() - tp
        fp = cm[:, idx].sum() - tp
        tn = cm.sum() - (tp + fn + fp)

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        per_class_metrics[name] = {
            "sensitivity": float(sens),
            "specificity": float(spec),
            "precision": float(prec),
            "support": int(tp + fn),
        }

    # 5. Melanoma-specific critical metrics (Class 4 = 'mel')
    mel_idx = class_names.index("mel") if "mel" in class_names else 4
    melanoma_sensitivity = per_class_metrics["mel"]["sensitivity"]
    melanoma_specificity = per_class_metrics["mel"]["specificity"]

    report_dict = {
        "balanced_accuracy": float(balanced_acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_roc_auc": float(macro_auc),
        "melanoma_sensitivity": float(melanoma_sensitivity),
        "melanoma_specificity": float(melanoma_specificity),
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
    }

    return report_dict
