"""
Evaluate the Option A HAM10000 7-Class Visual Ensemble (8-view TTA, ZERO metadata, ZERO leakage):
- best_convnext384_ham7_v27.pt (ConvNeXt-Small HAM7 specialist)
- best_swin384_ham7_v27.pt (Swin-Base HAM7 specialist)
- Also checks adding 9-class generalists v2.5 + v2.6 (first 7 classes normalized).
Reports Top-1, Balanced Accuracy, Macro F1, ROC-AUC, Top-2, Top-3, and per-class sensitivity.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES, MultiDomainSkinDataset
from src.data.transforms import get_val_transforms

HAM7_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def load_model(ckpt_path: Path, num_classes: int, device: torch.device) -> ConvNeXt384MultimodalModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bname = str(ckpt.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384"))
    m = ConvNeXt384MultimodalModel(num_classes=num_classes, pretrained=False, backbone_name=bname).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m


def eval_probs(probs: np.ndarray, targets: np.ndarray, tag: str) -> None:
    preds = np.argmax(probs, axis=1)
    top1 = float((preds == targets).mean())
    top2 = float(np.mean([targets[i] in np.argsort(-probs[i])[:2] for i in range(len(targets))]))
    top3 = float(np.mean([targets[i] in np.argsort(-probs[i])[:3] for i in range(len(targets))]))
    bal = float(balanced_accuracy_score(targets, preds))
    f1 = float(f1_score(targets, preds, average="macro"))
    auc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro"))
    print(
        f"[{tag:34s}] Top-1={top1*100:.2f}% | Bal={bal*100:.2f}% | F1={f1*100:.2f}% | "
        f"AUC={auc:.4f} | Top-2={top2*100:.2f}% | Top-3={top3*100:.2f}%"
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    val_df = df[(df["dataset"] == "ham10000") & (df["split"] == "val")].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, PROJECT_ROOT, transform=tfm, is_training=False, classes=HAM7_CLASSES)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    m_c7 = load_model(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_ham7_v27.pt", 7, device)
    m_s7 = load_model(PROJECT_ROOT / "experiments/checkpoints/best_swin384_ham7_v27.pt", 7, device)
    m_c9 = load_model(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", len(MULTIDOMAIN_CLASSES), device)
    m_s9 = load_model(PROJECT_ROOT / "experiments/checkpoints/best_swin384_v26_visual.pt", len(MULTIDOMAIN_CLASSES), device)

    pc7_l, ps7_l, pc9_l, ps9_l, y_l = [], [], [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc="HAM7 4-Model 8-TTA"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            pc7_l.append(m_c7.predict_tta(imgs, meta)["probs"].cpu().numpy())
            ps7_l.append(m_s7.predict_tta(imgs, meta)["probs"].cpu().numpy())
            p9c = m_c9.predict_tta(imgs, meta)["probs"].cpu().numpy()[:, :7]
            p9c /= np.clip(p9c.sum(axis=1, keepdims=True), 1e-8, None)
            pc9_l.append(p9c)
            p9s = m_s9.predict_tta(imgs, meta)["probs"].cpu().numpy()[:, :7]
            p9s /= np.clip(p9s.sum(axis=1, keepdims=True), 1e-8, None)
            ps9_l.append(p9s)
            y_l.append(batch["label"].numpy())

    pc7 = np.vstack(pc7_l)
    ps7 = np.vstack(ps7_l)
    pc9 = np.vstack(pc9_l)
    ps9 = np.vstack(ps9_l)
    y = np.concatenate(y_l)

    print(f"\n=== HAM10000 FOLD-0 HELD-OUT VAL ({len(y)} images, 8-view TTA, ZERO LEAKAGE) ===")
    eval_probs(pc7, y, "ConvNeXt-Small HAM7 (v2.7 M1)")
    eval_probs(ps7, y, "Swin-Base HAM7 (v2.7 M2)")
    for wc in [0.6, 0.5, 0.4, 0.3]:
        eval_probs(wc * pc7 + (1 - wc) * ps7, y, f"HAM7 Ensemble ({wc:.1f} Conv + {1-wc:.1f} Swin)")
    # 4-model ensemble (HAM7 specialists + v2.5/v2.6 generalists)
    eval_probs(0.35 * pc7 + 0.45 * ps7 + 0.10 * pc9 + 0.10 * ps9, y, "4-Model (0.35c7+0.45s7+0.10c9+0.10s9)")
    eval_probs(0.30 * pc7 + 0.40 * ps7 + 0.15 * pc9 + 0.15 * ps9, y, "4-Model (0.30c7+0.40s7+0.15c9+0.15s9)")

    best_p = 0.35 * pc7 + 0.45 * ps7 + 0.10 * pc9 + 0.10 * ps9
    preds = np.argmax(best_p, axis=1)
    print("\nPer-class Sensitivity (4-Model Ensemble):")
    for i, c in enumerate(HAM7_CLASSES):
        m = y == i
        print(f"  {c.upper():4s} (n={int(m.sum()):4d}): {(preds[m]==i).mean()*100:.2f}%")


if __name__ == "__main__":
    main()
