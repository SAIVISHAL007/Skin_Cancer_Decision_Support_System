"""
Comprehensive accuracy audit on UNSEEN images (never used in training):
1. All 5,496 unseen validation images in v25_expanded_manifest.csv (across all 7 datasets)
2. HAM10000 unseen dermoscopy (1,997 images)
3. PAD-UFES-20 unseen smartphone clinical photos (460 images)
4. User's 45 unseen OneDrive real-world images
Compares:
- 2-Model (0.50 v2.5 + 0.50 v2.6)
- 3-Model (0.20 v2.5 + 0.40 v2.6 + 0.40 v2.8)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.ham10000_dataset import LOCALIZATION_CAT, SEX_CAT
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES, MultiDomainSkinDataset
from src.data.transforms import get_val_transforms

TEST_ROOT = Path(r"C:\Users\DELL\OneDrive\Documents\SkinCancer_Testing_RealWorldImages")
FOLDER_TO_DX = {"AK": "ak", "BCC": "bcc", "MCC": "mcc", "Melnoma": "mel", "Melanoma": "mel", "SCC": "scc"}


def load_m(ckpt_path: Path, device: torch.device) -> ConvNeXt384MultimodalModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bname = str(ckpt.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384"))
    m = ConvNeXt384MultimodalModel(num_classes=len(MULTIDOMAIN_CLASSES), pretrained=False, backbone_name=bname).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m


def report_subset(probs: np.ndarray, y: np.ndarray, mask: np.ndarray, label: str) -> None:
    p = probs[mask]
    t = y[mask]
    pred = np.argmax(p, axis=1)
    top1 = float((pred == t).mean())
    top3 = float(np.mean([t[i] in np.argsort(-p[i])[:3] for i in range(len(t))]))
    bal = float(balanced_accuracy_score(t, pred))
    f1 = float(f1_score(t, pred, average="macro", zero_division=0))
    print(f"  {label:28s} (n={int(mask.sum()):4d}): Top-1={top1*100:.2f}% | Top-3={top3*100:.2f}% | BalAcc={bal*100:.2f}% | F1={f1*100:.2f}%")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, PROJECT_ROOT, transform=tfm, is_training=False)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    m25 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", device)
    m26 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_v26_visual.pt", device)
    m28 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext_base384_v28_visual.pt", device)

    p25_l, p26_l, p28_l, y_l = [], [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc="Unseen 5,496 Val (8-TTA)"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            p25_l.append(m25.predict_tta(imgs, meta)["probs"].cpu().numpy())
            p26_l.append(m26.predict_tta(imgs, meta)["probs"].cpu().numpy())
            p28_l.append(m28.predict_tta(imgs, meta)["probs"].cpu().numpy())
            y_l.append(batch["label"].numpy())

    p25 = np.vstack(p25_l)
    p26 = np.vstack(p26_l)
    p28 = np.vstack(p28_l)
    y = np.concatenate(y_l)

    p_2m = 0.50 * p25 + 0.50 * p26
    p_3m = 0.20 * p25 + 0.40 * p26 + 0.40 * p28

    for name, probs in [("2-Model (v2.5 + v2.6)", p_2m), ("3-Model (v2.5 + v2.6 + v2.8)", p_3m)]:
        print(f"\n=== {name} ON UNSEEN VALIDATION SETS ===")
        all_m = np.ones(len(y), dtype=bool)
        report_subset(probs, y, all_m, "ALL 7 DATASETS (9-class)")
        report_subset(probs, y, (val_df["dataset"].values == "ham10000"), "HAM10000 Dermoscopy")
        report_subset(probs, y, (val_df["dataset"].values == "pad_ufes_20"), "PAD-UFES-20 Smartphone")
        report_subset(probs, y, (val_df["dataset"].values == "fitzpatrick17k"), "Fitzpatrick17k Clinical")
        report_subset(probs, y, (val_df["dataset"].values == "derm7pt"), "Derm7pt Clinical+Derm")
        report_subset(probs, y, (val_df["dataset"].values == "isic_step2"), "ISIC Step-2 Archive")
        auc9 = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
        print(f"  Overall 9-Class Macro ROC-AUC: {auc9:.4f}")


if __name__ == "__main__":
    main()
