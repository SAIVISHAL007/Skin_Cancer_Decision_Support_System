"""
Option A: HAM10000 7-Class Visual-Only Specialist Fine-Tune (384x384).
- Strictly trains on HAM10000 train split (8,018) and evaluates on held-out Fold-0 val (1,997).
- Asserts 0 overlap on group_id, source_image_id, and image_path.
- Warm-starts from v2.5 ConvNeXt-Small or v2.6 Swin-Base (copies first 7 class head weights).
- Uses MixUp + Label-Smoothed CrossEntropy + CosineAnnealingLR + 8-view TTA final audit.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.multidomain_dataset import MultiDomainSkinDataset
from src.data.transforms import get_train_transforms, get_val_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

HAM7_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def warm_start_from_9class(model: ConvNeXt384MultimodalModel, ckpt_path: Path, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    dst_state = model.state_dict()
    for k, v in src_state.items():
        if k in dst_state and dst_state[k].shape == v.shape:
            dst_state[k] = v
        elif k in {"head.5.weight", "head.5.bias"} and k in dst_state:
            # Copy first 7 classes (ak, bcc, bkl, df, mel, nv, vasc) from 9-class head
            dst_state[k] = v[:7].clone()
    model.load_state_dict(dst_state, strict=True)
    logger.info(f"Warm-started 7-class specialist from {ckpt_path.name} (copied 7/9 head rows strictly)")


def make_ham_sampler(df: pd.DataFrame, power: float = 0.20) -> WeightedRandomSampler:
    cls_to_idx = {c: i for i, c in enumerate(HAM7_CLASSES)}
    labels = df["dx"].map(cls_to_idx).values
    counts = np.bincount(labels, minlength=len(HAM7_CLASSES)).astype(np.float64)
    w_cls = np.power(1.0 / np.maximum(counts, 1.0), power)
    w_cls /= w_cls.mean()
    sample_w = w_cls[labels]
    return WeightedRandomSampler(weights=sample_w.tolist(), num_samples=len(df), replacement=True)


def train_epoch(
    model: ConvNeXt384MultimodalModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_accum: int = 2,
    mixup_prob: float = 0.40,
    mixup_alpha: float = 0.25,
    label_smoothing: float = 0.06,
) -> float:
    model.train()
    total_loss = 0.0
    n_run = 0
    optimizer.zero_grad(set_to_none=True)
    total_iters = len(loader)
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    for idx, batch in enumerate(tqdm(loader, desc="HAM7 Train", leave=True)):
        imgs = batch["image"].to(device, non_blocking=True)
        meta = torch.zeros_like(batch["metadata"].to(device, non_blocking=True))
        labels = batch["label"].to(device, non_blocking=True)

        use_mix = np.random.rand() < mixup_prob and imgs.size(0) > 1
        if use_mix:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(imgs.size(0), device=device)
            imgs = lam * imgs + (1.0 - lam) * imgs[perm]
            labels_b = labels[perm]
        else:
            lam = 1.0
            labels_b = labels

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(imgs, meta, apply_temperature=False)
            logits = out["logits"]
            if use_mix:
                loss = (lam * ce(logits, labels) + (1.0 - lam) * ce(logits, labels_b)) / float(grad_accum)
            else:
                loss = ce(logits, labels) / float(grad_accum)

        scaler.scale(loss).backward()
        if (idx + 1) % grad_accum == 0 or (idx + 1) == total_iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item()) * float(grad_accum)
        n_run += 1

    return total_loss / max(1, n_run)


@torch.no_grad()
def eval_ham(model: ConvNeXt384MultimodalModel, loader: DataLoader, device: torch.device, full_tta8: bool = False) -> Dict:
    model.eval()
    probs_list, labels_list = [], []
    for batch in tqdm(loader, desc="HAM7 Val" + (" (8-TTA)" if full_tta8 else " (2-TTA)"), leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        meta = torch.zeros_like(batch["metadata"].to(device, non_blocking=True))
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            if full_tta8:
                probs = model.predict_tta(imgs, meta)["probs"]
            else:
                p1 = model(imgs, meta, apply_temperature=True)["probs"]
                p2 = model(torch.flip(imgs, dims=[3]), meta, apply_temperature=True)["probs"]
                probs = 0.5 * (p1 + p2)
        probs_list.append(probs.cpu().numpy())
        labels_list.append(batch["label"].numpy())

    probs = np.vstack(probs_list)
    targets = np.concatenate(labels_list)
    preds = np.argmax(probs, axis=1)
    top1 = float((preds == targets).mean())
    top3 = float(np.mean([targets[i] in np.argsort(-probs[i])[:3] for i in range(len(targets))]))
    bal = float(balanced_accuracy_score(targets, preds))
    f1 = float(f1_score(targets, preds, average="macro"))
    auc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro"))
    return {"top1": top1, "top3": top3, "bal_acc": bal, "macro_f1": f1, "auc": auc}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm_start", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k_ft_in1k_384")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6.0e-5)
    parser.add_argument("--save_name", type=str, default="best_convnext384_ham7_v27.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv")
    df = df[df["dataset"] == "ham10000"].copy()
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    assert len(set(train_df["group_id"]) & set(val_df["group_id"])) == 0
    assert len(set(train_df["source_image_id"]) & set(val_df["source_image_id"])) == 0
    assert len(set(train_df["image_path"]) & set(val_df["image_path"])) == 0

    logger.info(f"HAM10000 7-Class Specialist ({args.backbone}) | Train={len(train_df)} | Val={len(val_df)} | zero leakage")

    train_ds = MultiDomainSkinDataset(
        train_df, PROJECT_ROOT, transform=get_train_transforms(img_size=(384, 384)), is_training=True, classes=HAM7_CLASSES
    )
    val_ds = MultiDomainSkinDataset(
        val_df, PROJECT_ROOT, transform=get_val_transforms(img_size=(384, 384)), is_training=False, classes=HAM7_CLASSES
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=make_ham_sampler(train_df, power=0.20), num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = ConvNeXt384MultimodalModel(num_classes=len(HAM7_CLASSES), pretrained=False, backbone_name=args.backbone).to(device)
    warm_start_from_9class(model, PROJECT_ROOT / args.warm_start, device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr * 0.45},
            {"params": list(model.meta_encoder.parameters()) + list(model.head.parameters()), "lr": args.lr * 2.5},
        ],
        weight_decay=2e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    out_path = PROJECT_ROOT / "experiments/checkpoints" / args.save_name

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, scaler, device, grad_accum=args.grad_accum)
        m = eval_ham(model, val_loader, device, full_tta8=False)
        scheduler.step()
        logger.info(
            f"Epoch {epoch}/{args.epochs} | Loss: {loss:.4f} | Top-1: {m['top1']*100:.2f}% | "
            f"BalAcc: {m['bal_acc']*100:.2f}% | MacroF1: {m['macro_f1']*100:.2f}% | "
            f"AUC: {m['auc']:.4f} | Top-3: {m['top3']*100:.2f}%"
        )
        score = 0.70 * m["top1"] + 0.30 * m["bal_acc"]
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "arch": "convnext384_multimodal",
                    "visual_only": True,
                    "backbone_name": args.backbone,
                    "input_size": 384,
                    "epoch": epoch,
                    "num_classes": len(HAM7_CLASSES),
                    "class_names": HAM7_CLASSES,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": m,
                },
                out_path,
            )
            logger.info(f"Saved Best HAM7 Checkpoint -> {out_path.name} (Top-1: {m['top1']*100:.2f}%, AUC: {m['auc']:.4f})")

    # Final 8-view TTA audit on best saved checkpoint
    best_ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    m8 = eval_ham(model, val_loader, device, full_tta8=True)
    logger.info(
        f"FINAL 8-VIEW TTA [{out_path.name}]: Top-1={m8['top1']*100:.2f}% | "
        f"BalAcc={m8['bal_acc']*100:.2f}% | MacroF1={m8['macro_f1']*100:.2f}% | "
        f"AUC={m8['auc']:.4f} | Top-3={m8['top3']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
