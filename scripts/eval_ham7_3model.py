"""
Evaluate the 3-Model HAM10000 7-Class Specialist Visual Ensemble (8-view TTA, ZERO metadata, ZERO leakage):
- best_convnext384_ham7_v27.pt (ConvNeXt-Small HAM7)
- best_swin384_ham7_v27.pt (Swin-Base HAM7)
- best_convnext_base384_ham7_v29.pt (ConvNeXt-Base HAM7)
Sweeps blend weights and reports Top-1, Balanced Accuracy, Macro F1, ROC-AUC, Top-2, Top-3.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.multidomain_dataset import MultiDomainSkinDataset
from src.data.transforms import get_val_transforms

HAM7_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def load_m(ckpt_path: Path, device: torch.device) -> ConvNeXt384MultimodalModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bname = str(ckpt.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384"))
    m = ConvNeXt384MultimodalModel(num_classes=len(HAM7_CLASSES), pretrained=False, backbone_name=bname).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m


def show(probs: np.ndarray, y: np.ndarray, tag: str) -> None:
    pred = np.argmax(probs, axis=1)
    top1 = float((pred == y).mean())
    top2 = float(np.mean([y[i] in np.argsort(-probs[i])[:2] for i in range(len(y))]))
    top3 = float(np.mean([y[i] in np.argsort(-probs[i])[:3] for i in range(len(y))]))
    bal = float(balanced_accuracy_score(y, pred))
    f1 = float(f1_score(y, pred, average="macro"))
    auc = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
    print(f"[{tag:34s}] Top-1={top1*100:.2f}% | Bal={bal*100:.2f}% | F1={f1*100:.2f}% | AUC={auc:.4f} | Top-2={top2*100:.2f}% | Top-3={top3*100:.2f}%")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    val_df = df[(df["dataset"] == "ham10000") & (df["split"] == "val")].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, PROJECT_ROOT, transform=tfm, is_training=False, classes=HAM7_CLASSES)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    m_cs = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_ham7_v27.pt", device)
    m_sw = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_ham7_v27.pt", device)
    m_cb = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext_base384_ham7_v29.pt", device)

    pcs_l, psw_l, pcb_l, y_l = [], [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc="HAM7 3-Model 8-TTA"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            pcs_l.append(m_cs.predict_tta(imgs, meta)["probs"].cpu().numpy())
            psw_l.append(m_sw.predict_tta(imgs, meta)["probs"].cpu().numpy())
            pcb_l.append(m_cb.predict_tta(imgs, meta)["probs"].cpu().numpy())
            y_l.append(batch["label"].numpy())

    pcs = np.vstack(pcs_l)
    psw = np.vstack(psw_l)
    pcb = np.vstack(pcb_l)
    y = np.concatenate(y_l)

    print(f"\n=== HAM10000 HELD-OUT VAL ({len(y)} images, 8-view TTA, ZERO LEAKAGE) ===")
    show(pcs, y, "M1: ConvNeXt-Small HAM7")
    show(psw, y, "M2: Swin-Base HAM7")
    show(pcb, y, "M3: ConvNeXt-Base HAM7 (v2.9)")
    show(0.50 * pcs + 0.50 * psw, y, "2-Model (0.50 CS + 0.50 Swin)")
    show((pcs + psw + pcb) / 3.0, y, "3-Model Equal (0.33/0.33/0.33)")
    show(0.30 * pcs + 0.40 * psw + 0.30 * pcb, y, "3-Model (0.30 CS + 0.40 Swin + 0.30 CB)")
    show(0.25 * pcs + 0.40 * psw + 0.35 * pcb, y, "3-Model (0.25 CS + 0.40 Swin + 0.35 CB)")


if __name__ == "__main__":
    main()
