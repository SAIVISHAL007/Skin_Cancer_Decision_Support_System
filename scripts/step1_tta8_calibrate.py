"""
Step 1: Benchmark 4-view vs 8-view Dihedral TTA + Validation Temperature/Logit Calibration on v2.4.
- Evaluates on 4,544-image v23_clinical_scc_manifest.csv val set (zero metadata).
- Evaluates HAM10000 7-class equivalent (1,997 val).
- Evaluates blind 45-image OneDrive real-world folder (zero metadata).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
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


@torch.no_grad()
def predict_tta8(model: ConvNeXt384MultimodalModel, x: torch.Tensor, meta: torch.Tensor) -> np.ndarray:
    x90 = torch.rot90(x, k=1, dims=[2, 3])
    views = [
        x,
        torch.flip(x, dims=[3]),
        torch.flip(x, dims=[2]),
        torch.flip(x, dims=[2, 3]),
        x90,
        torch.flip(x90, dims=[3]),
        torch.flip(x90, dims=[2]),
        torch.flip(x90, dims=[2, 3]),
    ]
    prob_sum = None
    for v in views:
        out = model(v, meta, apply_temperature=True)
        p = out["probs"]
        prob_sum = p if prob_sum is None else (prob_sum + p)
    assert prob_sum is not None
    return (prob_sum / 8.0).cpu().numpy()


def report_metrics(probs: np.ndarray, targets: np.ndarray, val_df: pd.DataFrame, tag: str) -> None:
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
    print(f"\n[{tag}]")
    print(f"  9-Class Val (4,544): BalAcc={bal*100:.2f}% | MacroF1={f1*100:.2f}% | AUC={auc:.4f}")
    print(f"  HAM10000 7c (1,997): Top-1={h_top1*100:.2f}% | BalAcc={h_bal*100:.2f}% | MacroF1={h_f1*100:.2f}% | AUC={h_auc:.4f}")


def score_realworld(rows: List[Dict], probs_list: List[np.ndarray], tag: str) -> None:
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
        f"  Real-World [{tag}]: Top-1={tot_ok}/{tot_n} ({tot_ok/tot_n*100:.1f}%) | "
        f"Top-3={tot_ok+tot_near}/{tot_n} ({(tot_ok+tot_near)/tot_n*100:.1f}%) | " + " ".join(parts)
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    ckpt = torch.load(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v24_visual.pt", map_location=device, weights_only=False)
    model = ConvNeXt384MultimodalModel(num_classes=len(MULTIDOMAIN_CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    manifest = pd.read_csv(PROJECT_ROOT / "experiments/configs/v23_clinical_scc_manifest.csv")
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    val_ds = MultiDomainSkinDataset(val_df, project_root=PROJECT_ROOT, transform=tfm)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    probs8_list, targets_list = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc="8-view TTA"):
            imgs = batch["image"].to(device)
            meta = torch.zeros_like(batch["metadata"].to(device))
            probs8_list.append(predict_tta8(model, imgs, meta))
            targets_list.append(batch["label"].numpy())

    p8 = np.vstack(probs8_list)
    targets = np.concatenate(targets_list)

    report_metrics(p8, targets, val_df, "v2.4 + 8-View TTA")

    # Fit scalar temperature on log(p8)
    log_p8 = np.log(np.clip(p8, 1e-8, 1.0))
    res = minimize(
        lambda t: float(F.cross_entropy(torch.tensor(log_p8 / max(0.25, float(t[0])), dtype=torch.float32), torch.tensor(targets, dtype=torch.long)).item()),
        x0=[1.0],
        bounds=[(0.4, 3.0)],
        method="L-BFGS-B",
    )
    opt_T = float(res.x[0])
    p8_temp = F.softmax(torch.tensor(log_p8 / opt_T, dtype=torch.float32), dim=-1).numpy()
    report_metrics(p8_temp, targets, val_df, f"v2.4 + 8-View TTA + Temp T={opt_T:.3f}")

    # Real-world 45-image folder
    meta0 = torch.zeros((1, 1 + len(SEX_CAT) + len(LOCALIZATION_CAT)), dtype=torch.float32, device=device)
    rows, rw8 = [], []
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
                rw8.append(predict_tta8(model, x, meta0)[0])
            rows.append({"true_dx": dx})

    print("\n=== REAL-WORLD 45-IMAGE FOLDER ===")
    score_realworld(rows, rw8, "8-View TTA")


if __name__ == "__main__":
    main()
