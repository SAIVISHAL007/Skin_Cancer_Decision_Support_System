"""Evaluate v2.5 visual-only (8-view TTA) vs v2.4 and blend on 5,496 val, HAM10000 7c, and 45-img real-world folder."""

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


def report_val(probs: np.ndarray, targets: np.ndarray, val_df: pd.DataFrame, tag: str) -> None:
    preds = np.argmax(probs, axis=1)
    bal = balanced_accuracy_score(targets, preds)
    f1 = f1_score(targets, preds, average="macro")
    auc = roc_auc_score(targets, probs, multi_class="ovr", average="macro")
    print(f"\n[{tag}]")
    print(f"  9-Class Val ({len(val_df)}): BalAcc={bal*100:.2f}% | MacroF1={f1*100:.2f}% | AUC={auc:.4f}")
    for i, c in enumerate(MULTIDOMAIN_CLASSES):
        m = targets == i
        if m.sum() > 0:
            print(f"    {c.upper():4s} (n={int(m.sum()):4d}): {(preds[m]==i).mean()*100:.2f}%")
    ham_mask = (val_df["dataset"].values == "ham10000") & (targets < 7)
    hp = probs[ham_mask, :7]
    hp = hp / np.clip(hp.sum(axis=1, keepdims=True), 1e-8, None)
    ht = targets[ham_mask]
    hpred = np.argmax(hp, axis=1)
    print(
        f"  HAM10000 7c ({int(ham_mask.sum())}): Top-1={(hpred==ht).mean()*100:.2f}% | "
        f"BalAcc={balanced_accuracy_score(ht, hpred)*100:.2f}% | "
        f"MacroF1={f1_score(ht, hpred, average='macro')*100:.2f}% | "
        f"AUC={roc_auc_score(ht, hp, multi_class='ovr', average='macro'):.4f}"
    )


def score_rw(rows: List[Dict], probs_list: List[np.ndarray], tag: str) -> None:
    tot_ok = tot_near = tot_wrong = tot_n = 0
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
            tot_ok += ok
            tot_near += near
            tot_wrong += wrong
            tot_n += len(idxs)
    print(
        f"  RW [{tag}]: Top-1={tot_ok}/{tot_n} ({tot_ok/tot_n*100:.1f}%) | "
        f"Top-3={tot_ok+tot_near}/{tot_n} ({(tot_ok+tot_near)/tot_n*100:.1f}%) | " + " ".join(parts)
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    c25 = torch.load(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", map_location=device, weights_only=False)
    m25 = ConvNeXt384MultimodalModel(num_classes=len(MULTIDOMAIN_CLASSES), pretrained=False).to(device)
    m25.load_state_dict(c25["model_state_dict"], strict=True)
    m25.eval()

    c24 = torch.load(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v24_visual.pt", map_location=device, weights_only=False)
    m24 = ConvNeXt384MultimodalModel(num_classes=len(MULTIDOMAIN_CLASSES), pretrained=False).to(device)
    m24.load_state_dict(c24["model_state_dict"], strict=True)
    m24.eval()

    manifest = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, project_root=PROJECT_ROOT, transform=tfm)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    p25_list, t_list = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc="v2.5 8-view TTA"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            p25_list.append(m25.predict_tta(imgs, meta)["probs"].cpu().numpy())
            t_list.append(batch["label"].numpy())

    p25 = np.vstack(p25_list)
    targets = np.concatenate(t_list)
    report_val(p25, targets, val_df, "v2.5 Visual-Only (8-view TTA)")

    meta0 = torch.zeros((1, 1 + len(SEX_CAT) + len(LOCALIZATION_CAT)), dtype=torch.float32, device=device)
    rows, rw24, rw25 = [], [], []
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
                rw24.append(m24.predict_tta(x, meta0)["probs"][0].cpu().numpy())
                rw25.append(m25.predict_tta(x, meta0)["probs"][0].cpu().numpy())
            rows.append({"true_dx": dx})

    print("\n=== REAL-WORLD 45-IMAGE FOLDER (8-View TTA, ZERO meta) ===")
    score_rw(rows, rw24, "v2.4 alone")
    score_rw(rows, rw25, "v2.5 alone")
    score_rw(rows, [0.4 * a + 0.6 * b for a, b in zip(rw24, rw25)], "0.40 v2.4 + 0.60 v2.5")


if __name__ == "__main__":
    main()
