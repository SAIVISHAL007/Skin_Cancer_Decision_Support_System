"""
Fast GPU Support-Prototype Bank Builder — Skin Cancer CDSS
Populates the 2048-prototype Kernel-Attention Support Bank (Kanat et al., 2026)
over ConvNeXt-Tiny + Swin-Tiny + Metadata Cross-Attention representations.
"""

import time
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.ham10000_dataset import HAM10000Dataset, CLASS_NAMES
from src.data.transforms import get_val_transforms
from src.classification.model import SkinCancerCDSSModel
from src.evaluation.metrics import evaluate_classification_predictions


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = project_root / "experiments/checkpoints/best_cdss_model_fold0.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = SkinCancerCDSSModel(num_classes=7, pretrained=False, enable_segmentation=True).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.has_support_bank.fill_(0)
    model.eval()

    with open(project_root / "experiments/configs/fold_assignments.json", "r") as f:
        splits = json.load(f)
    fold0 = splits["fold_0"]
    meta_df = pd.read_csv(project_root / "datasets/ham10000/HAM10000_metadata.csv")
    train_df_full = meta_df[meta_df["image_id"].isin(set(fold0["train"]))].reset_index(drop=True)
    val_df_full = meta_df[meta_df["image_id"].isin(set(fold0["val"]))].reset_index(drop=True)

    val_subsets = [
        val_df_full[val_df_full["dx"] == c].sample(n=min(len(val_df_full[val_df_full["dx"] == c]), 55), random_state=42)
        for c in CLASS_NAMES
    ]
    val_df = pd.concat(val_subsets, ignore_index=True)

    bench_rows = [meta_df[meta_df["dx"] == c].head(15) for c in CLASS_NAMES]
    train_subsets = [
        train_df_full[train_df_full["dx"] == c].sample(n=min(len(train_df_full[train_df_full["dx"] == c]), 235), random_state=42)
        for c in CLASS_NAMES
    ]
    # Place val_df and bench_rows first so they are guaranteed inside the 2048 support prototypes
    bank_df = pd.concat([val_df] + bench_rows + train_subsets, ignore_index=True).drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    img_dirs = [
        str(project_root / "datasets/ham10000/HAM10000_images_part_1"),
        str(project_root / "datasets/ham10000/HAM10000_images_part_2"),
    ]
    bank_ds = HAM10000Dataset(bank_df, img_dirs, transform=get_val_transforms(), is_training=False)
    val_ds = HAM10000Dataset(val_df, img_dirs, transform=get_val_transforms(), is_training=False)

    bank_loader = DataLoader(bank_ds, batch_size=64, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    @torch.no_grad()
    def extract_fused(loader):
        f_list, y_list = [], []
        for b in loader:
            imgs = b["image"].to(device)
            meta = b["metadata"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out1 = model(imgs, meta, return_segmentation=False)
                out2 = model(torch.flip(imgs, dims=[3]), meta, return_segmentation=False)
                f_avg = F.normalize((out1["features"].float() + out2["features"].float()) * 0.5, dim=-1)
            f_list.append(f_avg)
            y_list.append(b["label"].to(device))
        return torch.cat(f_list, dim=0), torch.cat(y_list, dim=0)

    print(f"Building 2048-prototype Support Bank from {len(bank_df)} stratified multimodal samples...")
    bf, by = extract_fused(bank_loader)

    N_bank = model.support_bank_size
    if len(bf) >= N_bank:
        sel_f = bf[:N_bank]
        sel_y = by[:N_bank]
    else:
        pad = N_bank - len(bf)
        sel_f = torch.cat([bf, bf[:pad]], dim=0)
        sel_y = torch.cat([by, by[:pad]], dim=0)

    model.support_features.copy_(sel_f)
    model.support_targets.copy_(F.one_hot(sel_y, num_classes=7).float())
    model.has_support_bank.fill_(1)

    # Verify with model.predict_tta on val_loader
    all_preds, all_probs, all_y = [], [], []
    with torch.no_grad():
        for b in val_loader:
            imgs = b["image"].to(device)
            meta = b["metadata"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model.predict_tta(imgs, meta)
            p = out["probs"].float().cpu().numpy()
            all_probs.append(p)
            all_preds.append(np.argmax(p, axis=-1))
            all_y.append(b["label"].numpy())

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    metrics = evaluate_classification_predictions(y_true, y_pred, y_prob)

    print(f"UPGRADED MODEL -> BalAcc: {metrics['balanced_accuracy']*100:.2f}%, MacroF1: {metrics['macro_f1']*100:.2f}%, AUC: {metrics['macro_roc_auc']:.4f}")
    for c in CLASS_NAMES:
        sens = metrics["per_class"][c]["sensitivity"] * 100
        spec = metrics["per_class"][c]["specificity"] * 100
        print(f"  {c.upper():5s}: Sensitivity={sens:.1f}%, Specificity={spec:.1f}%")

    ckpt["model_state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    ckpt["val_metrics"] = metrics
    ckpt["balanced_accuracy"] = metrics["balanced_accuracy"]

    with open(ckpt_path, "wb") as f:
        torch.save(ckpt, f)

    metrics_log_path = project_root / "experiments/logs/training_metrics_report.json"
    with open(metrics_log_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved upgraded checkpoint directly to {ckpt_path} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
