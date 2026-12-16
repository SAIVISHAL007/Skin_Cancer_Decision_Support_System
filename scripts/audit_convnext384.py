"""Audit best_convnext384_v3.pt on all 6 datasets + HAM10000 Fold-0 (7-class equiv) + 48 PAD-UFES-20 smartphone photos."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.ham10000_dataset import CLASS_NAMES
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES, MultiDomainSkinDataset
from src.data.transforms import get_val_transforms
from src.evaluation.metrics import evaluate_classification_predictions


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v3.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes = list(ckpt.get("class_names", MULTIDOMAIN_CLASSES))

    model = ConvNeXt384MultimodalModel(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v3_clean_manifest.csv")
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    ds = MultiDomainSkinDataset(val_df, PROJECT_ROOT, transform=get_val_transforms(img_size=(384, 384)), classes=classes)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for b in loader:
            imgs = b["image"].to(device)
            meta = b["metadata"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = model.predict_tta(imgs, meta)["probs"].cpu().numpy()
            all_probs.append(p)
            all_labels.append(b["label"].numpy())

    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.argmax(probs, axis=-1)

    m9 = evaluate_classification_predictions(y_true, y_pred, probs, class_names=classes)
    print(f"=== V3 CONVNEXT-SMALL 384px ALL 6 DATASETS ({len(val_df)} val, 4-view TTA) ===")
    print(f"BalAcc={m9['balanced_accuracy']*100:.2f}% | MacroF1={m9['macro_f1']*100:.2f}% | WeightedF1={m9['weighted_f1']*100:.2f}% | AUC={m9['macro_roc_auc']:.4f}")
    for c in classes:
        pc = m9["per_class"][c]
        print(f"  {c.upper():5s}: Sens={pc['sensitivity']*100:.1f}% | Spec={pc['specificity']*100:.1f}% | Prec={pc['precision']*100:.1f}% | Supp={pc['support']}")

    # HAM10000-only 7-class equivalent
    ham_mask = (val_df["dataset"] == "ham10000").values
    ham_df = val_df[ham_mask].reset_index(drop=True)
    ham_p9 = probs[ham_mask]
    ham_p7 = np.column_stack([
        ham_p9[:, 0] + ham_p9[:, 7],  # ak + scc -> akiec
        ham_p9[:, 1], ham_p9[:, 2], ham_p9[:, 3],
        ham_p9[:, 4], ham_p9[:, 5], ham_p9[:, 6],
    ])
    ham_p7 /= np.maximum(ham_p7.sum(axis=1, keepdims=True), 1e-8)
    dx_to_7 = {c: i for i, c in enumerate(CLASS_NAMES)}
    ham_y7 = np.array([dx_to_7[str(d)] for d in ham_df["orig_dx"]])
    m7 = evaluate_classification_predictions(ham_y7, np.argmax(ham_p7, axis=-1), ham_p7, class_names=CLASS_NAMES)
    print(f"\n=== HAM10000-ONLY FOLD-0 ({len(ham_df)} val, 7-class equiv, 4-view TTA) ===")
    print(f"Top-1={(np.argmax(ham_p7, axis=-1)==ham_y7).mean()*100:.2f}% | BalAcc={m7['balanced_accuracy']*100:.2f}% | MacroF1={m7['macro_f1']*100:.2f}% | AUC={m7['macro_roc_auc']:.4f}")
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

    with open(PROJECT_ROOT / "experiments/logs/v3_convnext384_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump({"all_domains_9class": m9, "ham10000_7class_equiv": m7}, f, indent=2)


if __name__ == "__main__":
    main()
