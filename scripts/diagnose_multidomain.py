"""
Diagnostic Audit for Multi-Domain 9-Class Model.
Evaluates:
1. Overall 9-class metrics & confusion matrix across all 5 datasets (4,737 val images).
2. HAM10000-only Fold-0 7-class equivalent metrics (collapsing ak+scc -> akiec).
3. Per-dataset top-1 accuracy and balanced accuracy breakdown.
4. Saves raw val probabilities + labels to experiments/logs/val_audit_probs.npz
   for zero-retrain calibration/threshold analysis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.model import SkinCancerCDSSModel
from src.data.ham10000_dataset import CLASS_NAMES
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES, MultiDomainSkinDataset
from src.data.transforms import get_val_transforms
from src.evaluation.metrics import evaluate_classification_predictions


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s2_path = PROJECT_ROOT / "experiments/checkpoints/best_cdss_multidomain_9class_s2.pt"
    ckpt_path = s2_path if s2_path.exists() else (PROJECT_ROOT / "experiments/checkpoints/best_cdss_multidomain_9class.pt")
    print(f"Auditing checkpoint: {ckpt_path.name}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = SkinCancerCDSSModel(num_classes=9, pretrained=False, enable_segmentation=True).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    manifest = pd.read_csv(PROJECT_ROOT / "experiments/configs/multidomain_manifest.csv")
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    ds = MultiDomainSkinDataset(val_df, PROJECT_ROOT, transform=get_val_transforms(), is_training=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for b in loader:
            imgs = b["image"].to(device)
            meta = b["metadata"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                o1 = model(imgs, meta, return_segmentation=False)
                o2 = model(torch.flip(imgs, dims=[3]), meta, return_segmentation=False)
                p = ((o1["probs"] + o2["probs"]) * 0.5).cpu().numpy()
            all_probs.append(p)
            all_labels.append(b["label"].numpy())

    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.argmax(probs, axis=-1)

    out_dir = PROJECT_ROOT / "experiments/logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "val_audit_probs.npz",
        probs=probs,
        y_true=y_true,
        datasets=val_df["dataset"].values.astype(str),
        modalities=val_df["modality"].values.astype(str),
        orig_dx=val_df["orig_dx"].values.astype(str),
    )

    m9 = evaluate_classification_predictions(y_true, y_pred, probs, class_names=MULTIDOMAIN_CLASSES)
    print(f"=== ALL 5 DOMAINS ({len(val_df)} val, 9-class) ===")
    print(
        f"BalAcc={m9['balanced_accuracy']*100:.2f}% | "
        f"MacroF1={m9['macro_f1']*100:.2f}% | AUC={m9['macro_roc_auc']:.4f}"
    )
    cm = pd.DataFrame(m9["confusion_matrix"], index=MULTIDOMAIN_CLASSES, columns=MULTIDOMAIN_CLASSES)
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm.to_string())

    ham_mask = (val_df["dataset"] == "ham10000").values
    ham_df = val_df[ham_mask].reset_index(drop=True)
    ham_p9 = probs[ham_mask]
    ham_p7 = np.zeros((len(ham_df), 7), dtype=np.float64)
    ham_p7[:, 0] = ham_p9[:, 0] + ham_p9[:, 7]
    ham_p7[:, 1] = ham_p9[:, 1]
    ham_p7[:, 2] = ham_p9[:, 2]
    ham_p7[:, 3] = ham_p9[:, 3]
    ham_p7[:, 4] = ham_p9[:, 4]
    ham_p7[:, 5] = ham_p9[:, 5]
    ham_p7[:, 6] = ham_p9[:, 6]
    ham_p7 /= np.maximum(ham_p7.sum(axis=1, keepdims=True), 1e-8)

    dx_to_7 = {c: i for i, c in enumerate(CLASS_NAMES)}
    ham_y7 = np.array([dx_to_7[str(d)] for d in ham_df["orig_dx"]])
    ham_pred7 = np.argmax(ham_p7, axis=-1)
    m7 = evaluate_classification_predictions(ham_y7, ham_pred7, ham_p7, class_names=CLASS_NAMES)
    print(f"\n=== HAM10000-ONLY FOLD-0 ({len(ham_df)} val, 7-class equiv) ===")
    print(
        f"BalAcc={m7['balanced_accuracy']*100:.2f}% | "
        f"MacroF1={m7['macro_f1']*100:.2f}% | AUC={m7['macro_roc_auc']:.4f}"
    )
    for c in CLASS_NAMES:
        pc = m7["per_class"][c]
        print(f"  {c.upper():5s}: Sens={pc['sensitivity']*100:.1f}% | Spec={pc['specificity']*100:.1f}% | Supp={pc['support']}")

    print("\n=== PER-DATASET 9-CLASS ACCURACY ===")
    for dname in sorted(val_df["dataset"].unique()):
        mask = (val_df["dataset"] == dname).values
        acc = (y_pred[mask] == y_true[mask]).mean() * 100
        present = np.unique(y_true[mask])
        per_c = [((y_pred[mask] == c) & (y_true[mask] == c)).sum() / max(1, (y_true[mask] == c).sum()) for c in present]
        print(f"  {dname:16s}: n={mask.sum():4d} | Top-1={acc:.2f}% | BalAcc(present)={np.mean(per_c)*100:.2f}%")

    # Save JSON summary
    summary = {
        "multidomain_9class": {
            "balanced_accuracy": m9["balanced_accuracy"],
            "macro_f1": m9["macro_f1"],
            "macro_roc_auc": m9["macro_roc_auc"],
            "per_class": m9["per_class"],
        },
        "ham10000_7class_equiv": {
            "balanced_accuracy": m7["balanced_accuracy"],
            "macro_f1": m7["macro_f1"],
            "macro_roc_auc": m7["macro_roc_auc"],
            "per_class": m7["per_class"],
        },
    }
    with open(out_dir / "multidomain_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved audit arrays & summary to {out_dir}")


if __name__ == "__main__":
    main()
