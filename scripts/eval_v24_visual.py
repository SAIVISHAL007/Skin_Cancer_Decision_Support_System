"""
Comprehensive audit of v2.4 visual-only 384x384 ConvNeXt-Small (best_convnext384_v24_visual.pt):
1. Full 4,544-image v23_clinical_scc_manifest.csv validation set (with zeroed metadata).
2. HAM10000 7-class equivalent subset metrics + SCC breakdown by dataset.
3. Blind 45-image OneDrive real-world test folder:
   - Verifies 100% metadata invariance (55/unk/unk vs 62/male/face vs zeroed meta).
   - Compares v2.4 vs v2.2 vs v2.3 vs ensembles.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.ham10000_dataset import LOCALIZATION_CAT, SEX_CAT
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES, MultiDomainSkinDataset
from src.data.transforms import get_val_transforms

TEST_ROOT = Path(r"C:\Users\DELL\OneDrive\Documents\SkinCancer_Testing_RealWorldImages")
FOLDER_TO_DX = {
    "AK": "ak",
    "BCC": "bcc",
    "MCC": "mcc",
    "Melnoma": "mel",
    "Melanoma": "mel",
    "SCC": "scc",
}
HAM7_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def make_meta(age_val: float, sex: str, loc: str, device: torch.device) -> torch.Tensor:
    age = np.array([[age_val]], dtype=np.float32)
    sex_oh = np.zeros((1, len(SEX_CAT)), dtype=np.float32)
    sex_oh[0, SEX_CAT.index(sex)] = 1.0
    loc_oh = np.zeros((1, len(LOCALIZATION_CAT)), dtype=np.float32)
    loc_oh[0, LOCALIZATION_CAT.index(loc)] = 1.0
    return torch.tensor(np.hstack([age, sex_oh, loc_oh]), dtype=torch.float32, device=device)


def load_ckpt_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    visual_only = bool(ckpt.get("visual_only", False))
    m = ConvNeXt384MultimodalModel(num_classes=len(MULTIDOMAIN_CLASSES), pretrained=False).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m, visual_only, ckpt


def score_realworld(rows: List[Dict], probs_list: List[np.ndarray], label: str) -> Dict:
    print(f"\n=== {label} ===")
    tot_ok = tot_near = tot_wrong = tot_n = 0
    per_dx = {}
    for dx in ["ak", "bcc", "mel", "scc", "mcc"]:
        idxs = [i for i, r in enumerate(rows) if r["true_dx"] == dx]
        if not idxs:
            continue
        ok = near = wrong = 0
        for i in idxs:
            p = probs_list[i]
            top3 = [MULTIDOMAIN_CLASSES[j] for j in np.argsort(-p)[:3]]
            if top3[0] == dx:
                ok += 1
            elif dx in top3[1:3]:
                near += 1
            else:
                wrong += 1
        print(f"  {dx.upper():4s} ({len(idxs):2d}): Correct={ok:2d} | Near={near:2d} | Wrong={wrong:2d} | Top-3={ok+near:2d}/{len(idxs)}")
        per_dx[dx] = {"n": len(idxs), "ok": ok, "near": near, "wrong": wrong}
        if dx != "mcc":
            tot_ok += ok
            tot_near += near
            tot_wrong += wrong
            tot_n += len(idxs)
    print(
        f"  TRAINED-4 TOTAL ({tot_n}): Correct={tot_ok} ({tot_ok/tot_n*100:.1f}%) | "
        f"Near={tot_near} | Wrong={tot_wrong} | Top-3={tot_ok+tot_near}/{tot_n} ({(tot_ok+tot_near)/tot_n*100:.1f}%)"
    )
    return {"per_dx": per_dx, "ok": tot_ok, "near": tot_near, "wrong": tot_wrong, "n": tot_n}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))

    ckpt24_path = PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v24_visual.pt"
    m24, v24_visual_only, ckpt24 = load_ckpt_model(ckpt24_path, device)
    print(f"Loaded v2.4 checkpoint: visual_only={v24_visual_only}, saved epoch={ckpt24.get('epoch')}, best_bal_acc={ckpt24.get('val_bal_acc')}")

    # 1. Full 4,544-image validation audit
    manifest = pd.read_csv(PROJECT_ROOT / "experiments/configs/v23_clinical_scc_manifest.csv")
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, project_root=PROJECT_ROOT, transform=tfm)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    all_probs, all_targets = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in val_loader:
            imgs = batch["image"].to(device)
            meta = batch["metadata"].to(device)
            if v24_visual_only:
                meta = torch.zeros_like(meta)
            out = m24.predict_tta(imgs, meta)
            all_probs.append(out["probs"].cpu().numpy())
            all_targets.append(batch["label"].numpy())

    probs = np.vstack(all_probs)
    targets = np.concatenate(all_targets)
    preds = np.argmax(probs, axis=1)

    bal_acc = balanced_accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro")
    auc = roc_auc_score(targets, probs, multi_class="ovr", average="macro")
    print(f"\n=== v2.4 FULL VAL ({len(val_df)} images, ZERO metadata) ===")
    print(f"  BalAcc={bal_acc*100:.2f}% | MacroF1={macro_f1*100:.2f}% | ROC-AUC={auc:.4f}")
    sens_map = {}
    for idx, cls_name in enumerate(MULTIDOMAIN_CLASSES):
        mask = targets == idx
        if mask.sum() > 0:
            s = float((preds[mask] == idx).mean())
            sens_map[cls_name] = round(s * 100, 2)
            print(f"  Sens {cls_name.upper():4s} (n={int(mask.sum()):4d}): {s*100:.2f}%")

    # SCC breakdown by dataset
    scc_idx = MULTIDOMAIN_CLASSES.index("scc")
    print("\n=== v2.4 SCC BREAKDOWN BY DATASET ===")
    for ds_name in sorted(val_df["dataset"].unique()):
        sub_mask = (val_df["dataset"].values == ds_name) & (targets == scc_idx)
        if sub_mask.sum() == 0:
            continue
        sub_p = probs[sub_mask]
        top1 = float((np.argmax(sub_p, axis=1) == scc_idx).mean())
        top3 = float(np.mean([scc_idx in np.argsort(-row)[:3] for row in sub_p]))
        print(f"  {ds_name:16s} (n={int(sub_mask.sum()):3d}): Top-1={top1*100:.1f}% | Top-3={top3*100:.1f}%")

    # HAM10000 7-class equivalent
    ham_mask = (val_df["dataset"].values == "ham10000") & (targets < 7)
    if ham_mask.sum() > 0:
        hp = probs[ham_mask, :7]
        hp = hp / np.clip(hp.sum(axis=1, keepdims=True), 1e-8, None)
        ht = targets[ham_mask]
        hpred = np.argmax(hp, axis=1)
        h_top1 = float((hpred == ht).mean())
        h_bal = balanced_accuracy_score(ht, hpred)
        h_f1 = f1_score(ht, hpred, average="macro")
        h_auc = roc_auc_score(ht, hp, multi_class="ovr", average="macro")
        print(f"\n=== v2.4 HAM10000 7-CLASS EQUIV (n={int(ham_mask.sum())}) ===")
        print(f"  Top-1={h_top1*100:.2f}% | BalAcc={h_bal*100:.2f}% | MacroF1={h_f1*100:.2f}% | ROC-AUC={h_auc:.4f}")

    # 2. Blind 45-image OneDrive real-world folder + metadata invariance check
    m22, _, _ = load_ckpt_model(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v3.pt", device)
    m23, _, _ = load_ckpt_model(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v23.pt", device)

    meta_zero = torch.zeros((1, 1 + len(SEX_CAT) + len(LOCALIZATION_CAT)), dtype=torch.float32, device=device)
    meta_unk = make_meta(0.55, "unknown", "unknown", device)
    meta_face = make_meta(0.62, "male", "face", device)

    rows: List[Dict] = []
    p24_zero, p24_unk, p24_face = [], [], []
    p22_face, p23_face = [], []
    p22_unk, p23_unk = [], []

    for folder in sorted(TEST_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        dx = FOLDER_TO_DX.get(folder.name)
        if dx is None:
            continue
        imgs = sorted([f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
        for f in imgs:
            rgb = np.array(Image.open(f).convert("RGB"))
            x = tfm(image=rgb)["image"].unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                # v2.4 with zeroed metadata (how it should be invoked)
                p24_zero.append(m24.predict_tta(x, meta_zero)["probs"][0].cpu().numpy())
                # v2.4 with raw unknown vs face metadata (check sensitivity if NOT zeroed)
                p24_unk.append(m24.predict_tta(x, meta_unk)["probs"][0].cpu().numpy())
                p24_face.append(m24.predict_tta(x, meta_face)["probs"][0].cpu().numpy())
                # v2.2 / v2.3 references
                p22_unk.append(m22.predict_tta(x, meta_unk)["probs"][0].cpu().numpy())
                p23_unk.append(m23.predict_tta(x, meta_unk)["probs"][0].cpu().numpy())
                p22_face.append(m22.predict_tta(x, meta_face)["probs"][0].cpu().numpy())
                p23_face.append(m23.predict_tta(x, meta_face)["probs"][0].cpu().numpy())
            rows.append({"folder": folder.name, "file": f.name, "true_dx": dx})

    score_realworld(rows, p24_zero, "v2.4 VISUAL-ONLY (zero meta — metadata-invariant!)")
    score_realworld(rows, p24_unk, "v2.4 raw meta (55/unk/unk — not zeroed)")
    score_realworld(rows, p24_face, "v2.4 raw meta (62/male/face — not zeroed)")
    score_realworld(rows, [0.65 * a + 0.35 * b for a, b in zip(p22_face, p23_face)], "Previous Live Ensemble (0.65 v2.2 + 0.35 v2.3) [62/male/face]")
    score_realworld(rows, [0.65 * a + 0.35 * b for a, b in zip(p22_unk, p23_unk)], "Previous Live Ensemble (0.65 v2.2 + 0.35 v2.3) [55/unk/unk]")
    score_realworld(rows, [0.5 * a + 0.3 * b + 0.2 * c for a, b, c in zip(p24_zero, p22_unk, p23_unk)], "Blend (0.50 v2.4_zero + 0.30 v2.2_unk + 0.20 v2.3_unk)")
    score_realworld(rows, [0.5 * a + 0.3 * b + 0.2 * c for a, b, c in zip(p24_zero, p22_face, p23_face)], "Blend (0.50 v2.4_zero + 0.30 v2.2_face + 0.20 v2.3_face)")

    print("\n=== PER-IMAGE SCC (v2.4 zero meta) ===")
    for i, r in enumerate(rows):
        if r["true_dx"] != "scc":
            continue
        p = p24_zero[i]
        top3 = [(MULTIDOMAIN_CLASSES[j], round(float(p[j]) * 100, 1)) for j in np.argsort(-p)[:3]]
        print(f"  {r['file']:10s} -> {top3}")


if __name__ == "__main__":
    main()
