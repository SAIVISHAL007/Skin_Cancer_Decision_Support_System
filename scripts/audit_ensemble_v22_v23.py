"""Honest side-by-side verification of v2.2 vs v2.3 vs 0.55*v2.2+0.45*v2.3 Ensemble on 4,544 val images."""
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


def eval_ckpt(path: Path, loader: DataLoader, device: torch.device) -> np.ndarray:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = ConvNeXt384MultimodalModel(num_classes=len(MULTIDOMAIN_CLASSES), pretrained=False).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    probs_list = []
    with torch.no_grad():
        for b in loader:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = m.predict_tta(b["image"].to(device), b["metadata"].to(device))["probs"].cpu().numpy()
            probs_list.append(p)
    return np.concatenate(probs_list, axis=0)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v23_clinical_scc_manifest.csv")
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    ds = MultiDomainSkinDataset(val_df, PROJECT_ROOT, transform=get_val_transforms(img_size=(384, 384)), classes=MULTIDOMAIN_CLASSES)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    y_true = np.array([MULTIDOMAIN_CLASSES.index(str(x)) for x in val_df["dx"]])

    p22 = eval_ckpt(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v3.pt", loader, device)
    p23 = eval_ckpt(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v23.pt", loader, device)
    p_ens = 0.55 * p22 + 0.45 * p23

    print(f"=== HONEST SIDE-BY-SIDE ON SAME {len(val_df)} HELD-OUT VAL IMAGES (4-view TTA) ===")
    summary = {}
    for label, p in [("v2.2 alone", p22), ("v2.3 alone", p23), ("Ensemble (0.55/0.45)", p_ens)]:
        pred = np.argmax(p, axis=-1)
        m = evaluate_classification_predictions(y_true, pred, p, class_names=MULTIDOMAIN_CLASSES)
        pc = m["per_class"]
        print(
            f"  {label:22s}: BalAcc={m['balanced_accuracy']*100:.2f}% | "
            f"MacroF1={m['macro_f1']*100:.2f}% | AUC={m['macro_roc_auc']:.4f} | "
            f"MEL={pc['mel']['sensitivity']*100:.1f}% BCC={pc['bcc']['sensitivity']*100:.1f}% "
            f"AK={pc['ak']['sensitivity']*100:.1f}% SCC={pc['scc']['sensitivity']*100:.1f}% DF={pc['df']['sensitivity']*100:.1f}%"
        )
        summary[label] = {
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_roc_auc": m["macro_roc_auc"],
        }

    # SCC by camera type for ensemble
    print("\n=== ENSEMBLE SCC BREAKDOWN BY DATASET ===")
    scc_mask = (val_df["dx"] == "scc").values
    scc_df = val_df[scc_mask].reset_index(drop=True)
    scc_p = p_ens[scc_mask]
    scc_top1 = np.argmax(scc_p, axis=-1)
    for dname in sorted(scc_df["dataset"].unique()):
        dm = (scc_df["dataset"] == dname).values
        t1 = (scc_top1[dm] == 7).mean() * 100
        t3 = np.mean([7 in np.argsort(-row)[:3] for row in scc_p[dm]]) * 100
        print(f"  SCC {dname:14s} (n={dm.sum():3d}): Top-1={t1:.1f}% | Top-3={t3:.1f}%")

    # HAM10000 7-class equiv for ensemble
    ham_mask = (val_df["dataset"] == "ham10000").values
    ham_p9 = p_ens[ham_mask]
    ham_p7 = np.column_stack([
        ham_p9[:, 0] + ham_p9[:, 7], ham_p9[:, 1], ham_p9[:, 2], ham_p9[:, 3],
        ham_p9[:, 4], ham_p9[:, 5], ham_p9[:, 6],
    ])
    ham_p7 /= np.maximum(ham_p7.sum(axis=1, keepdims=True), 1e-8)
    dx_to_7 = {c: i for i, c in enumerate(CLASS_NAMES)}
    ham_y7 = np.array([dx_to_7[str(d)] for d in val_df[ham_mask]["orig_dx"]])
    m7 = evaluate_classification_predictions(ham_y7, np.argmax(ham_p7, axis=-1), ham_p7, class_names=CLASS_NAMES)
    print(f"\n=== ENSEMBLE HAM10000-ONLY FOLD-0 ({len(ham_y7)} val, 7-class equiv) ===")
    print(f"  Top-1={(np.argmax(ham_p7, axis=-1)==ham_y7).mean()*100:.2f}% | BalAcc={m7['balanced_accuracy']*100:.2f}% | MacroF1={m7['macro_f1']*100:.2f}% | AUC={m7['macro_roc_auc']:.4f}")

    with open(PROJECT_ROOT / "experiments/logs/ensemble_v22_v23_audit.json", "w", encoding="utf-8") as f:
        json.dump({"comparison": summary, "ham10000_7class_equiv": m7}, f, indent=2)


if __name__ == "__main__":
    main()
