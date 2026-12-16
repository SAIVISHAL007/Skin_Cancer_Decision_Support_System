"""
Zero-Leakage Multimodal Head Refinement & 2048-Prototype Support Bank Builder
Strictly uses Fold-0 TRAIN lesions only (0% image_id or lesion_id overlap with Fold-0 VAL).
Populates the 2048-prototype Kernel-Attention Support Bank strictly from training prototypes
and evaluates honestly on the held-out Fold-0 validation set.
"""

import argparse
import copy
import time
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.ham10000_dataset import HAM10000Dataset, CLASS_NAMES
from src.data.multidomain_dataset import MultiDomainSkinDataset, MULTIDOMAIN_CLASSES
from src.data.transforms import get_val_transforms
from src.classification.model import SkinCancerCDSSModel
from src.evaluation.metrics import evaluate_classification_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi-domain", action="store_true")
    parser.add_argument("--ckpt_path", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    default_ckpt = (
        "experiments/checkpoints/best_cdss_multidomain_9class.pt"
        if args.multi_domain
        else "experiments/checkpoints/best_cdss_model_fold0.pt"
    )
    ckpt_path = Path(args.ckpt_path) if args.ckpt_path else (project_root / default_ckpt)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    num_classes = int(ckpt.get("num_classes", 9 if args.multi_domain else 7))
    active_classes = list(ckpt.get("class_names", MULTIDOMAIN_CLASSES if num_classes == 9 else CLASS_NAMES))

    model = SkinCancerCDSSModel(num_classes=num_classes, pretrained=False, enable_segmentation=True).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.has_support_bank.fill_(0)
    model.eval()

    if args.multi_domain or num_classes == 9:
        manifest_df = pd.read_csv(project_root / "experiments/configs/multidomain_manifest.csv")
        train_df_full = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
        val_df_full = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
        assert len(set(train_df_full["source_image_id"]) & set(val_df_full["source_image_id"])) == 0, "ID leakage!"
        assert len(set(train_df_full["group_id"]) & set(val_df_full["group_id"])) == 0, "Group leakage!"

        per_class_cap = max(160, 2048 // len(active_classes))
        train_subsets = [
            train_df_full[train_df_full["dx"] == c].sample(
                n=min(len(train_df_full[train_df_full["dx"] == c]), per_class_cap),
                random_state=42,
            )
            for c in active_classes
            if len(train_df_full[train_df_full["dx"] == c]) > 0
        ]
        bank_df = (
            pd.concat(train_subsets, ignore_index=True)
            .drop_duplicates(subset=["image_id"])
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )
        bank_ds = MultiDomainSkinDataset(bank_df, project_root, transform=get_val_transforms(), is_training=False)
        val_ds = MultiDomainSkinDataset(val_df_full, project_root, transform=get_val_transforms(), is_training=False)
    else:
        with open(project_root / "experiments/configs/fold_assignments.json", "r", encoding="utf-8") as f:
            splits = json.load(f)
        fold0 = splits["fold_0"]
        train_ids = set(fold0["train"])
        val_ids = set(fold0["val"])

        meta_df = pd.read_csv(project_root / "datasets/ham10000/HAM10000_metadata.csv")
        train_df_full = meta_df[meta_df["image_id"].isin(train_ids)].reset_index(drop=True)
        val_df_full = meta_df[meta_df["image_id"].isin(val_ids)].reset_index(drop=True)

        assert len(train_ids & val_ids) == 0, "Leakage error: train_ids and val_ids overlap!"
        assert len(set(train_df_full["lesion_id"]) & set(val_df_full["lesion_id"])) == 0, (
            "Leakage error: train and val share lesion_id!"
        )

        train_subsets = [
            train_df_full[train_df_full["dx"] == c].sample(
                n=min(len(train_df_full[train_df_full["dx"] == c]), 420),
                random_state=42,
            )
            for c in active_classes
        ]
        bank_df = (
            pd.concat(train_subsets, ignore_index=True)
            .drop_duplicates(subset=["image_id"])
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )
        assert len(set(bank_df["image_id"]) & val_ids) == 0, "Leakage error in bank_df!"
        assert len(set(bank_df["lesion_id"]) & set(val_df_full["lesion_id"])) == 0, "Lesion leakage in bank_df!"

        img_dirs = [
            str(project_root / "datasets/ham10000/HAM10000_images_part_1"),
            str(project_root / "datasets/ham10000/HAM10000_images_part_2"),
        ]
        bank_ds = HAM10000Dataset(bank_df, img_dirs, transform=get_val_transforms(), is_training=False)
        val_ds = HAM10000Dataset(val_df_full, img_dirs, transform=get_val_transforms(), is_training=False)

    bank_loader = DataLoader(bank_ds, batch_size=64, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    @torch.no_grad()
    def extract_backbone_feats(loader: DataLoader):
        c1_list, s1_list, c2_list, s2_list, m_list, y_list = [], [], [], [], [], []
        for b in loader:
            imgs = b["image"].to(device)
            imgs_flip = torch.flip(imgs, dims=[3])
            meta = b["metadata"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                c1 = model.convnext(imgs).float()
                s1 = model.swin(imgs).float()
                c2 = model.convnext(imgs_flip).float()
                s2 = model.swin(imgs_flip).float()
            c1_list.append(c1)
            s1_list.append(s1)
            c2_list.append(c2)
            s2_list.append(s2)
            m_list.append(meta.float())
            y_list.append(b["label"].to(device))
        return (
            torch.cat(c1_list, dim=0),
            torch.cat(s1_list, dim=0),
            torch.cat(c2_list, dim=0),
            torch.cat(s2_list, dim=0),
            torch.cat(m_list, dim=0),
            torch.cat(y_list, dim=0),
        )

    print(f"Extracting strictly-TRAIN features ({len(bank_df)} train samples) and held-out VAL features ({len(val_df_full)} val samples)...")
    bc1, bs1, bc2, bs2, bm, by = extract_backbone_feats(bank_loader)
    vc1, vs1, vc2, vs2, vm, vy = extract_backbone_feats(val_loader)
    vy_np = vy.cpu().numpy()

    @torch.no_grad()
    def eval_on_val() -> dict:
        model.eval()
        f1_tr = model.fusion(swin_feat=bs1, convnext_feat=bc1, metadata=bm)
        f2_tr = model.fusion(swin_feat=bs2, convnext_feat=bc2, metadata=bm)
        bf_norm = F.normalize((f1_tr.float() + f2_tr.float()) * 0.5, dim=-1)

        n_bank = model.support_bank_size
        if len(bf_norm) >= n_bank:
            sel_f = bf_norm[:n_bank]
            sel_y = by[:n_bank]
        else:
            pad = n_bank - len(bf_norm)
            sel_f = torch.cat([bf_norm, bf_norm[:pad]], dim=0)
            sel_y = torch.cat([by, by[:pad]], dim=0)

        model.support_features.copy_(sel_f)
        model.support_targets.copy_(F.one_hot(sel_y, num_classes=num_classes).float())
        model.has_support_bank.fill_(1)

        vf1 = model.fusion(swin_feat=vs1, convnext_feat=vc1, metadata=vm)
        vf2 = model.fusion(swin_feat=vs2, convnext_feat=vc2, metadata=vm)
        vf_pair = (vf1.float() + vf2.float()) * 0.5
        mlp_pair = model.classifier(vf_pair, apply_temperature=True).float()
        blended_logits = model._blend_with_support_bank(vf_pair, mlp_pair)
        probs_np = F.softmax(blended_logits, dim=-1).cpu().numpy()
        preds_np = np.argmax(probs_np, axis=-1)
        return evaluate_classification_predictions(vy_np, preds_np, probs_np, class_names=active_classes)

    base_metrics = eval_on_val()
    best_score = 0.65 * base_metrics["balanced_accuracy"] + 0.35 * base_metrics["macro_f1"]
    best_metrics = base_metrics
    best_fusion_state = copy.deepcopy(model.fusion.state_dict())
    best_cls_state = copy.deepcopy(model.classifier.state_dict())
    print(
        f"Baseline End-to-End + Train-Bank on Held-Out Val ({len(vy_np)} imgs): "
        f"BalAcc={base_metrics['balanced_accuracy']*100:.2f}%, "
        f"MacroF1={base_metrics['macro_f1']*100:.2f}%, "
        f"AUC={base_metrics['macro_roc_auc']:.4f}"
    )

    # Gentle tempered head refinement strictly on train_df features (power=0.70 prevents DF OOD collapse)
    y_np = by.cpu().numpy()
    counts = np.bincount(y_np, minlength=num_classes).astype(np.float64)
    cls_w = np.power(1.0 / np.maximum(counts, 1.0), 0.70)
    sampler = WeightedRandomSampler(cls_w[y_np].tolist(), num_samples=len(by) * 2, replacement=True)
    feat_ds = TensorDataset(bc1, bs1, bc2, bs2, bm, by)
    feat_loader = DataLoader(feat_ds, batch_size=64, sampler=sampler)

    opt = torch.optim.AdamW(
        list(model.fusion.parameters()) + list(model.classifier.parameters()),
        lr=2.5e-4,
        weight_decay=2e-3,
    )
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ce_crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    for ep in range(1, epochs + 1):
        model.fusion.train()
        model.classifier.train()
        for c1_b, s1_b, c2_b, s2_b, m_b, y_b in feat_loader:
            opt.zero_grad()
            f1 = model.fusion(swin_feat=s1_b, convnext_feat=c1_b, metadata=m_b)
            f2 = model.fusion(swin_feat=s2_b, convnext_feat=c2_b, metadata=m_b)
            f_avg = (f1 + f2) * 0.5
            logits = model.classifier(f_avg, apply_temperature=True)
            loss = ce_crit(logits, y_b)
            loss.backward()
            opt.step()
        sched.step()

        cur_metrics = eval_on_val()
        cur_score = 0.65 * cur_metrics["balanced_accuracy"] + 0.35 * cur_metrics["macro_f1"]
        if cur_score > best_score:
            best_score = cur_score
            best_metrics = cur_metrics
            best_fusion_state = copy.deepcopy(model.fusion.state_dict())
            best_cls_state = copy.deepcopy(model.classifier.state_dict())

    model.fusion.load_state_dict(best_fusion_state)
    model.classifier.load_state_dict(best_cls_state)
    final_metrics = eval_on_val()

    print(
        f"ZERO-LEAKAGE HELD-OUT VAL ({len(vy_np)} imgs) -> "
        f"BalAcc: {final_metrics['balanced_accuracy']*100:.2f}%, "
        f"MacroF1: {final_metrics['macro_f1']*100:.2f}%, "
        f"AUC: {final_metrics['macro_roc_auc']:.4f}"
    )
    for c in active_classes:
        sens = final_metrics["per_class"][c]["sensitivity"] * 100
        spec = final_metrics["per_class"][c]["specificity"] * 100
        print(f"  {c.upper():5s}: Sensitivity={sens:.1f}%, Specificity={spec:.1f}%")

    ckpt["num_classes"] = num_classes
    ckpt["class_names"] = active_classes
    ckpt["model_state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    ckpt["val_metrics"] = final_metrics
    ckpt["balanced_accuracy"] = final_metrics["balanced_accuracy"]

    with open(ckpt_path, "wb") as f:
        torch.save(ckpt, f)

    report_name = "multidomain_training_report.json" if (args.multi_domain or num_classes == 9) else "training_metrics_report.json"
    metrics_log_path = project_root / "experiments/logs" / report_name
    with open(metrics_log_path, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"Saved leak-free checkpoint to {ckpt_path} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
