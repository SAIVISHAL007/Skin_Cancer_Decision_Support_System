"""
Move 2: Validation-derived clinical SCC/BCC calibration check (zero leakage):
- Fits a simple class-multiplier / temperature only on PAD-UFES-20 + Fitzpatrick17k val (1,508 clinical imgs).
- Verifies on unseen 45-image OneDrive folder (never touched during fitting).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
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


def score_rw(rows: List[Dict], probs: np.ndarray, tag: str) -> None:
    t_ok = t_near = t_wrong = t_n = 0
    parts = []
    for dx in ["ak", "bcc", "mel", "scc", "mcc"]:
        idxs = [i for i, r in enumerate(rows) if r["true_dx"] == dx]
        ok = near = wrong = 0
        for i in idxs:
            top3 = [MULTIDOMAIN_CLASSES[j] for j in np.argsort(-probs[i])[:3]]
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
    print(f"[{tag:30s}] Top-1={t_ok}/{t_n} ({t_ok/t_n*100:.1f}%) | Top-3={t_ok+t_near}/{t_n} ({(t_ok+t_near)/t_n*100:.1f}%) | " + " ".join(parts))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    meta0 = torch.zeros((1, 1 + len(SEX_CAT) + len(LOCALIZATION_CAT)), dtype=torch.float32, device=device)

    m25 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", device)
    m26 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_v26_visual.pt", device)
    m28 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext_base384_v28_visual.pt", device)

    # 1. Clinical val set (PAD-UFES-20 + Fitzpatrick17k)
    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    clin_df = df[(df["split"] == "val") & (df["dataset"].isin(["pad_ufes_20", "fitzpatrick17k"]))].reset_index(drop=True)
    clin_ds = MultiDomainSkinDataset(clin_df, PROJECT_ROOT, transform=tfm, is_training=False)
    clin_loader = DataLoader(clin_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    p25_c, p26_c, p28_c, y_c = [], [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(clin_loader, desc="Clinical Val (1,508 imgs)"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            p25_c.append(m25.predict_tta(imgs, meta)["probs"].cpu().numpy())
            p26_c.append(m26.predict_tta(imgs, meta)["probs"].cpu().numpy())
            p28_c.append(m28.predict_tta(imgs, meta)["probs"].cpu().numpy())
            y_c.append(batch["label"].numpy())

    p_clin = 0.35 * np.vstack(p25_c) + 0.40 * np.vstack(p26_c) + 0.25 * np.vstack(p28_c)
    y_clin = np.concatenate(y_c)
    scc_idx = MULTIDOMAIN_CLASSES.index("scc")

    best_mult = 1.0
    best_bal = -1.0
    for mult in [1.0, 1.25, 1.5, 1.75, 2.0, 2.25]:
        adj = p_clin.copy()
        adj[:, scc_idx] *= mult
        adj /= np.clip(adj.sum(axis=1, keepdims=True), 1e-8, None)
        bal = float(balanced_accuracy_score(y_clin, np.argmax(adj, axis=1)))
        top1 = float((np.argmax(adj, axis=1) == y_clin).mean())
        print(f"  Clinical Val scc_mult={mult:.2f}: Top-1={top1*100:.2f}% | BalAcc={bal*100:.2f}%")
        if bal > best_bal:
            best_bal = bal
            best_mult = mult

    # 2. Verify on unseen 45-image OneDrive folder
    rows: List[Dict] = []
    p25_r, p26_r, p28_r = [], [], []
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
                p25_r.append(m25.predict_tta(x, meta0)["probs"][0].cpu().numpy())
                p26_r.append(m26.predict_tta(x, meta0)["probs"][0].cpu().numpy())
                p28_r.append(m28.predict_tta(x, meta0)["probs"][0].cpu().numpy())
            rows.append({"true_dx": dx})

    p_rw = 0.35 * np.vstack(p25_r) + 0.40 * np.vstack(p26_r) + 0.25 * np.vstack(p28_r)
    print(f"\n=== UNSEEN REAL-WORLD 45 IMAGES (best val scc_mult={best_mult:.2f}) ===")
    score_rw(rows, p_rw, "3-Model Base (scc_mult=1.00)")
    adj_rw = p_rw.copy()
    adj_rw[:, scc_idx] *= best_mult
    adj_rw /= np.clip(adj_rw.sum(axis=1, keepdims=True), 1e-8, None)
    score_rw(rows, adj_rw, f"3-Model + Val SCC (x{best_mult:.2f})")


if __name__ == "__main__":
    main()
