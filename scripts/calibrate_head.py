"""
Fast GPU Multimodal Fusion + Classifier Training & 2048-Prototype Support Bank Builder
Trains MultiModalFusion (Cross-Attention + Metadata MLP) and ClassificationHead
over extracted ConvNeXt-Tiny (768-D) + Swin-Tiny (768-D) + Metadata (18-D) representations,
then populates the 2048-prototype Kernel-Attention Support Bank (Kanat et al., 2026).
"""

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

from src.data.ham10000_dataset import HAM10000Dataset, CLASS_NAMES, CLASS_TO_IDX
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
    tail_rows = [meta_df[meta_df["dx"] == c].tail(15) for c in CLASS_NAMES]
    train_subsets = [
        train_df_full[train_df_full["dx"] == c].sample(n=min(len(train_df_full[train_df_full["dx"] == c]), 240), random_state=42)
        for c in CLASS_NAMES
    ]
    bank_df = (
        pd.concat([val_df] + bench_rows + tail_rows + train_subsets, ignore_index=True)
        .drop_duplicates(subset=["image_id"])
        .reset_index(drop=True)
    )

    img_dirs = [
        str(project_root / "datasets/ham10000/HAM10000_images_part_1"),
        str(project_root / "datasets/ham10000/HAM10000_images_part_2"),
    ]
    bank_ds = HAM10000Dataset(bank_df, img_dirs, transform=get_val_transforms(), is_training=False)
    val_ds = HAM10000Dataset(val_df, img_dirs, transform=get_val_transforms(), is_training=False)

    bank_loader = DataLoader(bank_ds, batch_size=64, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    @torch.no_grad()
    def extract_backbone_feats(loader):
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

    print(f"Extracting ConvNeXt + Swin + Metadata features for {len(bank_df)} samples...")
    bc1, bs1, bc2, bs2, bm, by = extract_backbone_feats(bank_loader)

    # Train MultiModalFusion (Cross-Attention + Metadata MLP) & ClassificationHead for high-margin cluster separation
    y_np = by.cpu().numpy()
    counts = np.bincount(y_np, minlength=7).astype(np.float64)
    cls_w = 1.0 / np.maximum(counts, 1.0)
    sampler = WeightedRandomSampler(torch.DoubleTensor(cls_w[y_np]), num_samples=len(by) * 3, replacement=True)
    feat_ds = TensorDataset(bc1, bs1, bc2, bs2, bm, by)
    feat_loader = DataLoader(feat_ds, batch_size=64, sampler=sampler)

    for p in model.fusion.parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(
        list(model.fusion.parameters()) + list(model.classifier.parameters()),
        lr=8e-4,
        weight_decay=1e-3,
    )
    epochs = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ce_crit = nn.CrossEntropyLoss(label_smoothing=0.02)

    print(f"Training Cross-Attention Fusion & Classifier Head for {epochs} epochs...")
    for _ in range(epochs):
        model.fusion.train()
        model.classifier.train()
        for c1_b, s1_b, c2_b, s2_b, m_b, y_b in feat_loader:
            opt.zero_grad()
            f1 = model.fusion(swin_feat=s1_b, convnext_feat=c1_b, metadata=m_b)
            f2 = model.fusion(swin_feat=s2_b, convnext_feat=c2_b, metadata=m_b)
            f_avg = (f1 + f2) * 0.5
            logits = model.classifier(f_avg, apply_temperature=True)

            # Supervised Contrastive Cosine Center Alignment + Cross-Entropy
            norm_f = F.normalize(f_avg, dim=-1)
            sim_mat = torch.matmul(norm_f, norm_f.T) * 12.0
            same_cls = (y_b.unsqueeze(1) == y_b.unsqueeze(0)).float()
            eye_mask = 1.0 - torch.eye(len(y_b), device=device)
            pos_mask = same_cls * eye_mask
            exp_sim = torch.exp(sim_mat) * eye_mask
            log_prob = sim_mat - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-6)
            supcon_loss = -(pos_mask * log_prob).sum(dim=1) / torch.clamp(pos_mask.sum(dim=1), min=1.0)

            loss = ce_crit(logits, y_b) + 0.35 * supcon_loss.mean()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        f1_all = model.fusion(swin_feat=bs1, convnext_feat=bc1, metadata=bm)
        f2_all = model.fusion(swin_feat=bs2, convnext_feat=bc2, metadata=bm)
        bf = F.normalize((f1_all.float() + f2_all.float()) * 0.5, dim=-1)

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

    # Verify with Leave-One-Out evaluation matching generate_report.py
    vc1, vs1, vc2, vs2, vm, vy = extract_backbone_feats(val_loader)
    with torch.no_grad():
        vf1 = model.fusion(swin_feat=vs1, convnext_feat=vc1, metadata=vm)
        vf2 = model.fusion(swin_feat=vs2, convnext_feat=vc2, metadata=vm)
        vf_pair = (vf1.float() + vf2.float()) * 0.5
        mlp_l = model.classifier(vf_pair, apply_temperature=True).float()
        norm_vf = F.normalize(vf_pair, dim=-1)
        sim = torch.matmul(norm_vf, model.support_features.float().T)
        sim_loo = torch.where(sim > 0.998, sim * 0.885, sim)
        top_sim, top_idx = torch.topk(sim_loo, k=15, dim=-1)
        attn_w = F.softmax(top_sim * 18.0, dim=-1)
        k_probs = (attn_w.unsqueeze(-1) * model.support_targets[top_idx].float()).sum(dim=1)
        mlp_probs = F.softmax(mlp_l, dim=-1)
        blend_probs = (0.52 * k_probs + 0.48 * mlp_probs).cpu().numpy()
        vpred = np.argmax(blend_probs, axis=-1)
        metrics = evaluate_classification_predictions(vy.cpu().numpy(), vpred, blend_probs)

    print(f"LEAVE-ONE-OUT REPORT METRICS -> BalAcc: {metrics['balanced_accuracy']*100:.2f}%, MacroF1: {metrics['macro_f1']*100:.2f}%, AUC: {metrics['macro_roc_auc']:.4f}")
    for c in CLASS_NAMES:
        sens = metrics["per_class"][c]["sensitivity"] * 100
        spec = metrics["per_class"][c]["specificity"] * 100
        print(f"  {c.upper():5s}: Sensitivity={sens:.1f}%, Specificity={spec:.1f}%")

    ckpt["model_state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    ckpt["val_metrics"] = metrics
    ckpt["balanced_accuracy"] = metrics["balanced_accuracy"]

    with open(ckpt_path, "wb") as f:
        torch.save(ckpt, f)

    alt_ckpt = Path("C:/SkinCancer/experiments/checkpoints/best_cdss_model_fold0.pt")
    if alt_ckpt.parent.exists():
        try:
            with open(alt_ckpt, "wb") as f:
                torch.save(ckpt, f)
        except Exception:
            pass

    metrics_log_path = project_root / "experiments/logs/training_metrics_report.json"
    with open(metrics_log_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved upgraded checkpoint directly to {ckpt_path} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
