"""
Clean High-Resolution (384x384) Multimodal Training Script — Skin Cancer CDSS v3.0
Trains ConvNeXt-Small (ImageNet-22k pretrained, native 384x384) with 18-D metadata fusion.
- Zero pseudo-mask segmentation noise
- Zero data leakage (asserts 0 overlap on source_image_id and group_id)
- FP16 mixed precision + gradient accumulation for RTX 3050 6GB GPU
- 4-view dihedral TTA validation? Uses fast 2-view hflip TTA per epoch, 4-view in final audit.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.classification.losses import FocalLoss
from src.data.multidomain_dataset import MultiDomainSkinDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.evaluation.metrics import evaluate_classification_predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def make_sampler(
    df: pd.DataFrame,
    class_names: List[str],
    samples_per_epoch: int,
    domain_power: float = 0.35,
) -> WeightedRandomSampler:
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    labels = df["dx"].map(cls_to_idx).values
    counts = np.bincount(labels, minlength=len(class_names)).astype(np.float64)
    w_cls = np.power(1.0 / np.maximum(counts, 1.0), 0.72)

    priority = {
        "mel": 1.30,
        "bcc": 1.20,
        "ak": 1.20,
        "scc": 1.35,
        "mcc": 1.35,
        "df": 1.15,
        "vasc": 1.05,
        "bkl": 1.00,
        "nv": 0.90,
        "rash": 0.85,
    }
    for c, mult in priority.items():
        if c in cls_to_idx:
            w_cls[cls_to_idx[c]] *= mult

    sample_w = w_cls[labels]
    if domain_power > 0 and "dataset" in df.columns:
        ds_counts = df["dataset"].value_counts().to_dict()
        ds_w = np.array(
            [1.0 / np.power(max(1.0, float(ds_counts[d])), domain_power) for d in df["dataset"]],
            dtype=np.float64,
        )
        ds_w /= max(1e-8, ds_w.mean())
        sample_w = sample_w * ds_w

    # Boost clinical/smartphone SCC so dermoscopy doesn't dominate the SCC decision boundary
    if "modality" in df.columns:
        is_clin_scc = ((df["dx"] == "scc") & (df["modality"] == "clinical")).values
        if is_clin_scc.any():
            sample_w = np.where(is_clin_scc, sample_w * 2.2, sample_w)

    return WeightedRandomSampler(weights=sample_w.tolist(), num_samples=samples_per_epoch, replacement=True)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    grad_accum: int = 2,
    max_batches: int = 0,
    visual_only: bool = False,
    mixup_prob: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    n_run = 0
    optimizer.zero_grad(set_to_none=True)

    total_iters = min(len(loader), max_batches) if max_batches > 0 else len(loader)
    pbar = tqdm(loader, total=total_iters, desc="Training (384px)", leave=True)

    for idx, batch in enumerate(pbar):
        if max_batches > 0 and idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        if visual_only:
            metadata = torch.zeros_like(metadata)
        labels = batch["label"].to(device, non_blocking=True)
        use_mix = mixup_prob > 0.0 and np.random.rand() < mixup_prob and images.size(0) > 1
        if use_mix:
            lam = float(np.random.beta(0.25, 0.25))
            perm = torch.randperm(images.size(0), device=device)
            images = lam * images + (1.0 - lam) * images[perm]
            labels_b = labels[perm]
        else:
            lam = 1.0
            labels_b = labels

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(images, metadata, apply_temperature=False)
            if use_mix:
                loss = (lam * criterion(out["logits"], labels) + (1.0 - lam) * criterion(out["logits"], labels_b)) / float(grad_accum)
            else:
                loss = criterion(out["logits"], labels) / float(grad_accum)

        scaler.scale(loss).backward()
        if (idx + 1) % grad_accum == 0 or (idx + 1) == total_iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        step_loss = loss.item() * float(grad_accum)
        total_loss += step_loss
        n_run += 1
        pbar.set_postfix({"loss": f"{step_loss:.3f}"})

    return total_loss / max(1, n_run)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    visual_only: bool = False,
) -> Dict[str, Any]:
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    for batch in tqdm(loader, desc="Validating (384px TTA)", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        if visual_only:
            metadata = torch.zeros_like(metadata)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            o1 = model(images, metadata, apply_temperature=True)
            o2 = model(torch.flip(images, dims=[3]), metadata, apply_temperature=True)
            probs = ((o1["probs"] + o2["probs"]) * 0.5).cpu().numpy()

        all_probs.append(probs)
        all_preds.append(np.argmax(probs, axis=-1))
        all_labels.append(labels.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)
    return evaluate_classification_predictions(y_true, y_pred, y_probs, class_names=class_names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="experiments/configs/v3_clean_manifest.csv")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--max_train_batches", type=int, default=900)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--warm_start", type=str, default="")
    parser.add_argument("--visual_only", action="store_true")
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k_ft_in1k_384")
    parser.add_argument("--domain_power", type=float, default=0.35)
    parser.add_argument("--mixup_prob", type=float, default=0.0)
    parser.add_argument("--save_name", type=str, default="best_convnext384_v3.pt")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    manifest_path = Path(args.manifest) if Path(args.manifest).is_absolute() else (project_root / args.manifest)
    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    # Strict zero-leakage assertions
    assert len(set(train_df["source_image_id"]) & set(val_df["source_image_id"])) == 0, "ID leakage detected!"
    assert len(set(train_df["group_id"]) & set(val_df["group_id"])) == 0, "Group leakage detected!"

    # Preserve canonical class order (include mcc as class #10 only if present in manifest)
    base_order = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc", "scc", "rash", "mcc"]
    present = set(df["dx"].unique().tolist())
    class_names = [c for c in base_order if c in present]

    logger.info(
        f"🚀 Training Clean ConvNeXt-Small 384x384 on {device} | "
        f"{len(class_names)} classes: {class_names} | "
        f"Train pool={len(train_df)} | Val={len(val_df)}"
    )

    train_ds = MultiDomainSkinDataset(
        train_df, project_root, transform=get_train_transforms(img_size=(384, 384)), is_training=True, classes=class_names
    )
    val_ds = MultiDomainSkinDataset(
        val_df, project_root, transform=get_val_transforms(img_size=(384, 384)), is_training=False, classes=class_names
    )

    n_batches = args.max_train_batches if args.max_train_batches > 0 else max(1, len(train_df) // args.batch_size)
    samples_per_epoch = n_batches * args.batch_size
    sampler = make_sampler(train_df, class_names, samples_per_epoch=samples_per_epoch, domain_power=args.domain_power)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = ConvNeXt384MultimodalModel(
        num_classes=len(class_names),
        pretrained=(not bool(args.warm_start)),
        backbone_name=args.backbone,
    ).to(device)
    if args.warm_start:
        ws_path = Path(args.warm_start) if Path(args.warm_start).is_absolute() else (project_root / args.warm_start)
        ws_ckpt = torch.load(ws_path, map_location=device, weights_only=False)
        ws_state = ws_ckpt["model_state_dict"] if "model_state_dict" in ws_ckpt else ws_ckpt
        model.load_state_dict(ws_state, strict=False)
        logger.info(f"🔥 Warm-started 384px weights from {ws_path}")

    backbone_params = list(model.backbone.parameters())
    head_params = list(model.meta_encoder.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.45},
            {"params": head_params, "lr": args.lr * 2.0},
        ],
        weight_decay=2e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    cls_weight_map = {
        "ak": 1.15,
        "bcc": 1.15,
        "bkl": 1.00,
        "df": 1.15,
        "mel": 1.30,
        "nv": 0.90,
        "vasc": 1.00,
        "scc": 1.30,
        "rash": 0.85,
        "mcc": 1.30,
    }
    cls_w = torch.tensor([cls_weight_map.get(c, 1.0) for c in class_names], dtype=torch.float32, device=device)
    criterion = FocalLoss(gamma=1.0, weight=cls_w)

    out_dir = project_root / "experiments/checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = project_root / "experiments/logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_metrics: Dict[str, Any] = {}
    val_metrics: Dict[str, Any] = {}

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            device,
            grad_accum=args.grad_accum,
            max_batches=args.max_train_batches,
            visual_only=args.visual_only,
            mixup_prob=args.mixup_prob,
        )
        val_metrics = evaluate_model(model, val_loader, device, class_names=class_names, visual_only=args.visual_only)
        scheduler.step()

        b_acc = val_metrics["balanced_accuracy"]
        m_f1 = val_metrics["macro_f1"]
        auc = val_metrics["macro_roc_auc"]
        pc = val_metrics["per_class"]
        sens_str = ", ".join(
            f"{c.upper()}: {pc[c]['sensitivity']:.2f}" for c in ["mel", "bcc", "ak", "scc", "df", "mcc"] if c in pc
        )
        logger.info(
            f"Epoch {epoch}/{args.epochs} | Loss: {tr_loss:.4f} | "
            f"Bal Acc: {b_acc:.4f} | Macro F1: {m_f1:.4f} | ROC-AUC: {auc:.4f} | Sens [{sens_str}]"
        )

        score = 0.65 * b_acc + 0.35 * m_f1
        if score > best_score:
            best_score = score
            best_metrics = val_metrics
            ckpt_path = out_dir / args.save_name
            payload = {
                "arch": "convnext384_multimodal",
                "visual_only": bool(args.visual_only),
                "backbone_name": model.backbone_name,
                "input_size": 384,
                "epoch": epoch,
                "num_classes": len(class_names),
                "class_names": class_names,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "balanced_accuracy": b_acc,
            }
            with open(ckpt_path, "wb") as f:
                torch.save(payload, f)
            logger.info(f"✨ Saved Best 384px Checkpoint -> {ckpt_path} (BalAcc: {b_acc:.4f}, MacroF1: {m_f1:.4f})")

    report_path = log_dir / "convnext384_v3_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics or val_metrics, f, indent=2)
    logger.info(f"✅ ConvNeXt-Small 384px Training Complete! Report -> {report_path}")


if __name__ == "__main__":
    main()
