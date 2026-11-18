"""
Evaluation package for Skin Cancer CDSS.
"""

from .metrics import evaluate_classification_predictions, CLASS_NAMES

__all__ = [
    "evaluate_classification_predictions",
    "CLASS_NAMES",
]
