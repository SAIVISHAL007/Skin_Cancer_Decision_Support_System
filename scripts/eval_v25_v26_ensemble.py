"""
Evaluate the v2.5 (ConvNeXt-Small 384px) + v2.6 (Swin-Base 384px) Visual-Only Ensemble (8-view TTA, ZERO metadata):
- Full 5,496-image v25_expanded_manifest.csv val set
- 1,997-image HAM10000 7-class subset
- Blind 45-image OneDrive real-world folder
Sweeps blend weights w_convnext in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0].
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


def load_model(ckpt_path: Path, device: torch.device) -> ConvNeXt384MultimodalModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bname = str(ckpt.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384"))
    m = ConvNeXt384MultimodalModel(
        num_classes=len(MULTIDOMAIN_CLASSES),
        pretrained=False,
        backbone_name=bname,
    ).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m


def eval_probs(probs: np.ndarray, targets: np.ndarray, val_df: pd.DataFrame, tag: str) -> None:
    preds = np.argmax(probs, axis=1)
    bal = balanced_accuracy_score(targets, preds)
    f1 = f1_score(targets, preds, average="macro")
    auc = roc_auc_score(targets, probs, multi_class="ovr", average="macro")
    ham_mask = (val_df["dataset"].values == "ham10000") & (targets < 7)
    hp = probs[ham_mask, :7]
    hp = hp / np.clip(hp.sum(axis=1, keepdims=True), 1e-8, None)
    ht = targets[ham_mask]
    hpred = np.argmax(hp, axis=1)
    h_top1 = float((hpred == ht).mean())
    h_bal = balanced_accuracy_score(ht, hpred)
    h_f1 = f1_score(ht, hpred, average="macro")
    h_auc = roc_auc_score(ht, hp, multi_class="ovr", average="macro")
    print(
        f"[{tag:28s}] 9c: Bal={bal*100:.2f}% F1={f1*100:.2f}% AUC={auc:.4f} | "
        f"HAM7c: Top1={h_top1*100:.2f}% Bal={h_bal*100:.2f}% F1={h_f1*100:.2f}% AUC={h_auc:.4f}"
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
        f"  RW [{tag:24s}]: Top-1={tot_ok}/{tot_n} ({tot_ok/tot_n*100:.1f}%) | "
        f"Top-3={tot_ok+tot_near}/{tot_n} ({(tot_ok+tot_near)/tot_n*100:.1f}%) | " + " ".join(parts)
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    m_conv = load_model(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", device)
    m_swin = load_model(PROJECT_ROOT / "experiments/checkpoints/best_swin384_v26_visual.pt", device)

    manifest = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, project_root=PROJECT_ROOT, transform=tfm)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    pc_list, ps_list, t_list = [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc="v2.5 + v2.6 8-view TTA"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            pc_list.append(m_conv.predict_tta(imgs, meta)["probs"].cpu().numpy())
            ps_list.append(m_swin.predict_tta(imgs, meta)["probs"].cpu().numpy())
            t_list.append(batch["label"].numpy())

    pc = np.vstack(pc_list)
    ps = np.vstack(ps_list)
    targets = np.concatenate(t_list)

    print("\n=== 5,496-IMAGE VAL + HAM10000 7-CLASS (8-view TTA, ZERO META) ===")
    for w in [1.0, 0.7, 0.6, 0.5, 0.4, 0.3, 0.0]:
        blend = w * pc + (1.0 - w) * ps
        eval_probs(blend, targets, val_df, f"w_conv={w:.1f} / w_swin={1-w:.1f}")

    meta0 = torch.zeros((1, 1 + len(SEX_CAT) + len(LOCALIZATION_CAT)), dtype=torch.float32, device=device)
    rows, rwc, rws = [], [], []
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
                rwc.append(m_conv.predict_tta(x, meta0)["probs"][0].cpu().numpy())
                rws.append(m_swin.predict_tta(x, meta0)["probs"][0].cpu().numpy())
            rows.append({"true_dx": dx})

    print("\n=== REAL-WORLD 45-IMAGE FOLDER (8-view TTA, ZERO META) ===")
    for w in [1.0, 0.6, 0.5, 0.4, 0.0]:
        score_rw(rows, [w * a + (1.0 - w) * b for a, b in zip(rwc, rws)], f"w_conv={w:.1f}/w_swin={1-w:.1f}")


if __name__ == "__main__":
    main()
