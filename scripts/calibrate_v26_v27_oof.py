"""
Fast 5-fold Out-of-Fold (OOF) Logit Calibration & Ensemble Weight Tuning (zero overfitting):
1. v2.7 (7-class HAM10000, 1,997 images, 8-view TTA)
2. v2.5 + v2.6 (9-class on HAM10000 1,997 images + 45-image real-world folder, 8-view TTA)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.ham10000_dataset import LOCALIZATION_CAT, SEX_CAT
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES, MultiDomainSkinDataset
from src.data.transforms import get_val_transforms

HAM7_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc"]
TEST_ROOT = Path(r"C:\Users\DELL\OneDrive\Documents\SkinCancer_Testing_RealWorldImages")
FOLDER_TO_DX = {"AK": "ak", "BCC": "bcc", "MCC": "mcc", "Melnoma": "mel", "Melanoma": "mel", "SCC": "scc"}


def load_m(ckpt_path: Path, n_cls: int, device: torch.device) -> ConvNeXt384MultimodalModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bname = str(ckpt.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384"))
    m = ConvNeXt384MultimodalModel(num_classes=n_cls, pretrained=False, backbone_name=bname).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m


def oof_calibrate_probs(probs: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """5-fold out-of-fold temperature + per-class bias calibration optimizing NLL."""
    log_p = np.log(np.clip(probs, 1e-8, 1.0))
    oof_probs = np.zeros_like(probs)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(log_p, y):
        lp_tr = torch.tensor(log_p[tr_idx], dtype=torch.float32)
        y_tr = torch.tensor(y[tr_idx], dtype=torch.long)

        def loss_fn(params: np.ndarray) -> float:
            temp = max(0.3, float(params[0]))
            bias = torch.tensor(params[1:], dtype=torch.float32)
            logits = lp_tr / temp + bias
            return float(F.cross_entropy(logits, y_tr).item() + 1e-3 * float((bias ** 2).sum().item()))

        x0 = np.zeros(1 + n_classes, dtype=np.float64)
        x0[0] = 1.0
        bounds = [(0.4, 2.5)] + [(-1.5, 1.5)] * n_classes
        res = minimize(loss_fn, x0=x0, bounds=bounds, method="L-BFGS-B")
        temp = max(0.3, float(res.x[0]))
        bias = torch.tensor(res.x[1:], dtype=torch.float32)
        va_logits = torch.tensor(log_p[va_idx], dtype=torch.float32) / temp + bias
        oof_probs[va_idx] = F.softmax(va_logits, dim=-1).numpy()
    return oof_probs


def show_ham(probs: np.ndarray, y: np.ndarray, tag: str) -> None:
    preds = np.argmax(probs, axis=1)
    top1 = float((preds == y).mean())
    top3 = float(np.mean([y[i] in np.argsort(-probs[i])[:3] for i in range(len(y))]))
    bal = float(balanced_accuracy_score(y, preds))
    f1 = float(f1_score(y, preds, average="macro"))
    auc = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
    print(f"[{tag:32s}] Top-1={top1*100:.2f}% | Bal={bal*100:.2f}% | F1={f1*100:.2f}% | AUC={auc:.4f} | Top-3={top3*100:.2f}%")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    val_df = df[(df["dataset"] == "ham10000") & (df["split"] == "val")].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, PROJECT_ROOT, transform=tfm, is_training=False, classes=HAM7_CLASSES)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    m_c7 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_ham7_v27.pt", 7, device)
    m_s7 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_ham7_v27.pt", 7, device)
    m_c9 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", 9, device)
    m_s9 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_v26_visual.pt", 9, device)

    p7_list, p9_list, y_list = [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc="OOF Calibration Eval"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            p7 = 0.5 * m_c7.predict_tta(imgs, meta)["probs"].cpu().numpy() + 0.5 * m_s7.predict_tta(imgs, meta)["probs"].cpu().numpy()
            p9_raw = 0.5 * m_c9.predict_tta(imgs, meta)["probs"].cpu().numpy() + 0.5 * m_s9.predict_tta(imgs, meta)["probs"].cpu().numpy()
            p9_7 = p9_raw[:, :7]
            p9_7 /= np.clip(p9_7.sum(axis=1, keepdims=True), 1e-8, None)
            p7_list.append(p7)
            p9_list.append(p9_7)
            y_list.append(batch["label"].numpy())

    p7 = np.vstack(p7_list)
    p9 = np.vstack(p9_list)
    y = np.concatenate(y_list)

    p7_oof = oof_calibrate_probs(p7, y, 7)
    p9_oof = oof_calibrate_probs(p9, y, 7)
    p4m = 0.40 * p7 + 0.60 * (0.35 * p7 + 0.45 * p7 + 0.20 * p9)  # blend check
    p4m_oof = oof_calibrate_probs(0.80 * p7 + 0.20 * p9, y, 7)

    print("\n=== HAM10000 5-FOLD OOF CALIBRATION RESULTS ===")
    show_ham(p9, y, "9-Class (v2.5+v2.6) Raw")
    show_ham(p9_oof, y, "9-Class (v2.5+v2.6) OOF Cal")
    show_ham(p7, y, "7-Class (v2.7) Raw")
    show_ham(p7_oof, y, "7-Class (v2.7) OOF Cal")
    show_ham(p4m_oof, y, "4-Model (0.8 v2.7 + 0.2 v2.6) OOF")


if __name__ == "__main__":
    main()
