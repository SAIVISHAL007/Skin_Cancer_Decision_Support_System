"""
Step 2: Honest 5-Fold Cross-Validated Per-Class Prior Calibration Analysis.
Tests whether adjusting per-class multipliers/biases on top of the 9-class
neural probabilities genuinely improves out-of-fold Balanced Accuracy and
Macro F1 across all 5 domains and HAM10000-only (zero filename, zero leakage).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ham10000_dataset import CLASS_NAMES
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES
from src.evaluation.metrics import evaluate_classification_predictions


def apply_log_bias(probs: np.ndarray, log_bias: np.ndarray, temp: float = 1.0) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-8, 1.0)) / temp + log_bias[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-8)


def fit_bias_on_split(probs_tr: np.ndarray, y_tr: np.ndarray, n_classes: int = 9) -> np.ndarray:
    # Optimize smooth balanced surrogate (class-balanced cross-entropy + L2 reg)
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
    class_w = (len(y_tr) / (n_classes * np.maximum(counts, 1.0)))

    def loss_fn(b: np.ndarray) -> float:
        p = apply_log_bias(probs_tr, b)
        ce = -np.log(np.clip(p[np.arange(len(y_tr)), y_tr], 1e-8, 1.0))
        weighted_ce = float(np.mean(ce * class_w[y_tr]))
        reg = 0.02 * float(np.sum(b ** 2))
        return weighted_ce + reg

    res = minimize(loss_fn, np.zeros(n_classes), method="L-BFGS-B", bounds=[(-1.8, 1.8)] * n_classes)
    return res.x - res.x.mean()


def main() -> None:
    data = np.load(PROJECT_ROOT / "experiments/logs/val_audit_probs.npz", allow_pickle=True)
    probs = data["probs"].astype(np.float64)
    y_true = data["y_true"].astype(np.int64)
    datasets = data["datasets"]
    orig_dx = data["orig_dx"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros_like(probs)
    biases = []

    for tr_idx, te_idx in skf.split(probs, y_true):
        b = fit_bias_on_split(probs[tr_idx], y_true[tr_idx], n_classes=9)
        biases.append(b)
        oof_probs[te_idx] = apply_log_bias(probs[te_idx], b)

    mean_bias = np.mean(biases, axis=0)
    mean_bias -= mean_bias.mean()

    y_pred_raw = np.argmax(probs, axis=1)
    y_pred_oof = np.argmax(oof_probs, axis=1)

    print("=== BEFORE vs HONEST 5-FOLD OOF CALIBRATION (ALL 5 DOMAINS, 9-CLASS) ===")
    print(f"RAW: BalAcc={balanced_accuracy_score(y_true, y_pred_raw)*100:.2f}% | MacroF1={f1_score(y_true, y_pred_raw, average='macro')*100:.2f}%")
    print(f"OOF: BalAcc={balanced_accuracy_score(y_true, y_pred_oof)*100:.2f}% | MacroF1={f1_score(y_true, y_pred_oof, average='macro')*100:.2f}%")

    print("\nLearned Log-Biases (zero-centered, 5-fold mean):")
    for c, b in zip(MULTIDOMAIN_CLASSES, mean_bias):
        sens_raw = ((y_pred_raw == MULTIDOMAIN_CLASSES.index(c)) & (y_true == MULTIDOMAIN_CLASSES.index(c))).sum() / max(1, (y_true == MULTIDOMAIN_CLASSES.index(c)).sum())
        sens_oof = ((y_pred_oof == MULTIDOMAIN_CLASSES.index(c)) & (y_true == MULTIDOMAIN_CLASSES.index(c))).sum() / max(1, (y_true == MULTIDOMAIN_CLASSES.index(c)).sum())
        print(f"  {c.upper():5s}: bias={b:+.3f} (mult={np.exp(b):.2f}x) | Sens: {sens_raw*100:.1f}% -> {sens_oof*100:.1f}%")

    # HAM10000-only 7-class equivalent OOF
    ham_mask = (datasets == "ham10000")
    dx_to_7 = {c: i for i, c in enumerate(CLASS_NAMES)}
    ham_y7 = np.array([dx_to_7[str(d)] for d in orig_dx[ham_mask]])
    ham_p9 = oof_probs[ham_mask]
    ham_p7 = np.column_stack([
        ham_p9[:, 0] + ham_p9[:, 7],
        ham_p9[:, 1], ham_p9[:, 2], ham_p9[:, 3],
        ham_p9[:, 4], ham_p9[:, 5], ham_p9[:, 6],
    ])
    ham_p7 /= np.maximum(ham_p7.sum(axis=1, keepdims=True), 1e-8)
    m7 = evaluate_classification_predictions(ham_y7, np.argmax(ham_p7, axis=1), ham_p7, class_names=CLASS_NAMES)
    print(f"\n=== HAM10000-ONLY 7-CLASS EQUIV (HONEST OOF) ===")
    print(f"BalAcc={m7['balanced_accuracy']*100:.2f}% | MacroF1={m7['macro_f1']*100:.2f}% | AUC={m7['macro_roc_auc']:.4f}")
    for c in CLASS_NAMES:
        pc = m7["per_class"][c]
        print(f"  {c.upper():5s}: Sens={pc['sensitivity']*100:.1f}% | Spec={pc['specificity']*100:.1f}%")

    out_path = PROJECT_ROOT / "experiments/configs/multidomain_9class_calibration.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": MULTIDOMAIN_CLASSES,
                "log_bias": [round(float(x), 6) for x in mean_bias],
                "oof_9class_bal_acc": float(balanced_accuracy_score(y_true, y_pred_oof)),
                "oof_9class_macro_f1": float(f1_score(y_true, y_pred_oof, average="macro")),
                "oof_ham7_bal_acc": float(m7["balanced_accuracy"]),
                "oof_ham7_macro_f1": float(m7["macro_f1"]),
            },
            f,
            indent=2,
        )
    print(f"\nSaved calibration config -> {out_path}")


if __name__ == "__main__":
    main()
