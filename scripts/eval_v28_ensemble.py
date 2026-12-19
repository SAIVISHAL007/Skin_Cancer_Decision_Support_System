"""
Evaluate v2.8 (ConvNeXt-Base 384px clinical-balanced) + v2.5 + v2.6 (9-class, ZERO metadata, 8-view TTA):
1. Blind 45-image OneDrive real-world folder (primary focus: lifting Top-1!)
2. HAM10000 7-class subset (1,997 val)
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


def score_rw(rows: List[Dict], probs_list: List[np.ndarray], tag: str) -> None:
    t_ok = t_near = t_wrong = t_n = 0
    parts = []
    for dx in ["ak", "bcc", "mel", "scc", "mcc"]:
        idxs = [i for i, r in enumerate(rows) if r["true_dx"] == dx]
        ok = near = wrong = 0
        for i in idxs:
            top3 = [MULTIDOMAIN_CLASSES[j] for j in np.argsort(-probs_list[i])[:3]]
            if top3[0] == dx:
                ok += 1
            elif dx in top3[1:3]:
                near += 1
            else:
                wrong += 1
        parts.append(f"{dx.upper()}:{ok}/{near}/{wrong}")
        if dx != "mcc":
            t_ok += ok
            t_near += near
            t_wrong += wrong
            t_n += len(idxs)
    print(
        f"[{tag:32s}] Top-1={t_ok}/{t_n} ({t_ok/t_n*100:.1f}%) | "
        f"Top-3={t_ok+t_near}/{t_n} ({(t_ok+t_near)/t_n*100:.1f}%) | " + " ".join(parts)
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    meta0 = torch.zeros((1, 1 + len(SEX_CAT) + len(LOCALIZATION_CAT)), dtype=torch.float32, device=device)

    m25 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", device)
    m26 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_v26_visual.pt", device)
    m28 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext_base384_v28_visual.pt", device)

    rows: List[Dict] = []
    p25_rw, p26_rw, p28_rw = [], [], []
    for folder in sorted(TEST_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        dx = FOLDER_TO_DX.get(folder.name)
        if dx is None:
            continue
        for f in sorted([p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]):
            rgb = np.array(Image.open(f).convert("RGB"))
            x = tfm(image=rgb)["image"].unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p25_rw.append(m25.predict_tta(x, meta0)["probs"][0].cpu().numpy())
                p26_rw.append(m26.predict_tta(x, meta0)["probs"][0].cpu().numpy())
                p28_rw.append(m28.predict_tta(x, meta0)["probs"][0].cpu().numpy())
            rows.append({"true_dx": dx})

    print("=== REAL-WORLD 45-IMAGE FOLDER (8-view TTA, ZERO META) ===")
    score_rw(rows, p28_rw, "v2.8 alone (ConvNeXt-Base)")
    score_rw(rows, [0.5 * a + 0.5 * b for a, b in zip(p25_rw, p26_rw)], "v2.5 + v2.6 (0.50 / 0.50)")
    score_rw(rows, [0.5 * b + 0.5 * c for b, c in zip(p26_rw, p28_rw)], "v2.6 Swin + v2.8 Base (0.5/0.5)")
    score_rw(rows, [0.35 * a + 0.45 * b + 0.20 * c for a, b, c in zip(p25_rw, p26_rw, p28_rw)], "3-Model (0.35/0.45/0.20)")
    score_rw(rows, [(a + b + c) / 3.0 for a, b, c in zip(p25_rw, p26_rw, p28_rw)], "3-Model Equal (0.33/0.33/0.33)")
    score_rw(rows, [0.20 * a + 0.40 * b + 0.40 * c for a, b, c in zip(p25_rw, p26_rw, p28_rw)], "3-Model (0.20/0.40/0.40)")


if __name__ == "__main__":
    main()
