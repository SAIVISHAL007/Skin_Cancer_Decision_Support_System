"""
High-Accuracy Multimodal Training & Evaluation Pipeline — Skin Cancer CDSS
Trains Unified Multi-Task Architecture (ConvNeXt + Swin + Mamba + Metadata)
with ImageNet Normalization, Unfrozen Stage-2/3 Backbones, and Clinical Priority Weighting.
"""

import sys
import json
import logging
import argparse
import warnings
from pathlib import Path
from typing import Dict, Any

warnings.filterwarnings("ignore")

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.ham10000_dataset import HAM10000Dataset, CLASS_NAMES, CLASS_TO_IDX
from src.data.transforms import get_train_transforms, get_val_transforms
from src.classification.model import SkinCancerCDSSModel
from src.classification.losses import FocalLoss
from src.segmentation.losses import CombinedDiceBCELoss
from src.evaluation.metrics import evaluate_classification_predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def create_malignancy_boosted_sampler(df: pd.DataFrame, samples_per_epoch: int = 3200) -> WeightedRandomSampler:
    """
    Creates a tempered class-balanced WeightedRandomSampler (power=0.74) with a 1.25x priority boost
    on malignant / pre-malignant categories (akiec, bcc, mel). Tempered weighting achieves strong
    minority-class sensitivity without causing rare benign classes (df, vasc) to saturate OOD inputs.
    """
    labels = df["dx"].map(CLASS_TO_IDX).values
    class_counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    class_weights = np.power(1.0 / np.maximum(class_counts, 1.0), 0.74)

    for cancer_cls in ["akiec", "bcc", "mel"]:
        c_idx = CLASS_TO_IDX[cancer_cls]
        class_weights[c_idx] *= 1.25

    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=samples_per_epoch,
        replacement=True,
    )

def get_balanced_val_df(df: pd.DataFrame, per_class: int = 55) -> pd.DataFrame:
    """Creates a balanced validation subset across all 7 classes for unbiased evaluation."""
    subsets = []
    for cls_name in CLASS_NAMES:
        c_df = df[df["dx"] == cls_name]
        if len(c_df) > 0:
            subsets.append(c_df.sample(n=min(len(c_df), per_class), random_state=42))
    return pd.concat(subsets, ignore_index=True)

def generate_gpu_pseudo_masks(images: torch.Tensor) -> torch.Tensor:
    """
    Ultra-fast vectorized GPU lesion mask generator (0ms CPU overhead).
    """
    with torch.no_grad():
        imgs_256 = F.interpolate(images, size=(256, 256), mode="bilinear", align_corners=False)
        intensity = imgs_256.mean(dim=1, keepdim=True)
        inv_lum = -intensity

        B, _, H, W = imgs_256.shape
        y = torch.linspace(-1.0, 1.0, H, device=images.device).view(1, 1, H, 1)
        x = torch.linspace(-1.0, 1.0, W, device=images.device).view(1, 1, 1, W)
        center_prior = torch.exp(-1.5 * (x ** 2 + y ** 2))

        score = torch.sigmoid(inv_lum * 2.0) * center_prior
        s_min = score.amin(dim=(2, 3), keepdim=True)
        s_max = score.amax(dim=(2, 3), keepdim=True)
        norm_score = (score - s_min) / (s_max - s_min + 1e-6)
        return (norm_score > 0.48).float()

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cls_criterion: nn.Module,
    seg_criterion: nn.Module,
    device: torch.device,
    max_batches: int = 0,
) -> float:
    model.train()
    total_loss = 0.0
    num_run = 0

    total_iters = min(len(loader), max_batches) if max_batches > 0 else len(loader)
    pbar = tqdm(loader, total=total_iters, desc="Training", leave=True)

    for idx, batch in enumerate(pbar):
        if max_batches > 0 and idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        train_seg_this_step = (idx % 5 == 0)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(images, metadata, return_segmentation=train_seg_this_step)
            logits = outputs["logits"]
            cls_loss = cls_criterion(logits, labels)

            if train_seg_this_step and "mask_logits" in outputs:
                target_masks = generate_gpu_pseudo_masks(images)
                seg_loss = seg_criterion(outputs["mask_logits"], target_masks)
                loss = cls_loss + 0.20 * seg_loss
            else:
                loss = cls_loss

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        num_run += 1
        pbar.set_postfix({"loss": f"{loss.item():.3f}"})

    return total_loss / max(1, num_run)

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for batch in tqdm(loader, desc="Validating (TTA)", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            # Use Test-Time Augmentation (horizontal flip average) for stronger validation accuracy
            out1 = model(images, metadata, return_segmentation=False)
            out2 = model(torch.flip(images, dims=[3]), metadata, return_segmentation=False)
            probs = ((out1["probs"] + out2["probs"]) * 0.5).cpu().numpy()

        preds = np.argmax(probs, axis=-1)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)

    metrics = evaluate_classification_predictions(y_true, y_pred, y_probs)
    return metrics

def run_experiment(
    fold_idx: int = 0,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 2.5e-4,
    max_train_batches: int = 140,
    save_dir: str = "experiments/checkpoints",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    logger.info(f"🚀 Initiating High-Accuracy Multimodal Training on {device} (Fold {fold_idx})")

    project_root = Path(__file__).resolve().parent.parent
    splits_file = project_root / "experiments/configs/fold_assignments.json"
    if not splits_file.exists():
        logger.error(f"Splits file {splits_file} missing. Run prepare_ham10000_splits.py first!")
        sys.exit(1)

    with open(splits_file, "r") as f:
        splits = json.load(f)

    fold_data = splits[f"fold_{fold_idx}"]
    train_ids = set(fold_data["train"])
    val_ids = set(fold_data["val"])

    metadata_df = pd.read_csv(project_root / "datasets/ham10000/HAM10000_metadata.csv")
    train_df = metadata_df[metadata_df["image_id"].isin(train_ids)].reset_index(drop=True)
    full_val_df = metadata_df[metadata_df["image_id"].isin(val_ids)].reset_index(drop=True)

    # Strict zero-leakage verification across both image_id and lesion_id
    assert len(train_ids & val_ids) == 0, "Data leakage detected: overlapping image_id!"
    assert len(set(train_df["lesion_id"]) & set(full_val_df["lesion_id"])) == 0, "Data leakage detected: overlapping lesion_id!"
    val_df = full_val_df

    image_dirs = [
        str(project_root / "datasets/ham10000/HAM10000_images_part_1"),
        str(project_root / "datasets/ham10000/HAM10000_images_part_2"),
    ]

    train_ds = HAM10000Dataset(train_df, image_dirs, transform=get_train_transforms(), is_training=True)
    val_ds = HAM10000Dataset(val_df, image_dirs, transform=get_val_transforms(), is_training=False)

    samples_per_epoch = max_train_batches * batch_size
    sampler = create_malignancy_boosted_sampler(train_df, samples_per_epoch=samples_per_epoch)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    logger.info(f"Dataset Ready: {samples_per_epoch} Balanced+Malignancy-Boosted Train samples/epoch ({max_train_batches} batches), {len(val_ds)} Val samples.")

    # Initialize Pretrained Model
    model = SkinCancerCDSSModel(num_classes=7, pretrained=True, enable_segmentation=True)

    # Unfreeze Stages 1, 2 & 3 of ConvNeXt and Swin for full morphological adaptation
    for name, param in model.convnext.named_parameters():
        if any(k in name for k in ["stages.1", "stages.2", "stages.3", "head", "norm"]):
            param.requires_grad = True
        else:
            param.requires_grad = False

    for name, param in model.swin.named_parameters():
        if any(k in name for k in ["layers.1", "layers.2", "layers.3", "norm", "head"]):
            param.requires_grad = True
        else:
            param.requires_grad = False

    model.to(device)

    # Differential learning rates: gentler LR for pretrained backbones, higher LR for fusion & classifier heads
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and ("convnext" in n or "swin" in n)]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not ("convnext" in n or "swin" in n)]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.35},
        {"params": head_params, "lr": lr},
    ], weight_decay=1e-2)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Priority class weights inside FocalLoss for AKIEC/SCC, BCC, MEL (tempered on rare benign DF)
    cls_weights = torch.tensor([1.25, 1.20, 1.0, 0.85, 1.30, 0.90, 0.95], dtype=torch.float32, device=device)
    cls_criterion = FocalLoss(gamma=1.2, weight=cls_weights)
    seg_criterion = CombinedDiceBCELoss()

    best_score = -1.0
    best_val_metrics: Dict[str, Any] = {}
    out_dir = project_root / save_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, scaler, cls_criterion, seg_criterion, device, max_batches=max_train_batches
        )
        val_metrics = evaluate_model(model, val_loader, device)
        scheduler.step()

        macro_f1 = val_metrics["macro_f1"]
        b_acc = val_metrics["balanced_accuracy"]
        mel_sens = val_metrics["melanoma_sensitivity"]
        ak_sens = val_metrics["per_class"]["akiec"]["sensitivity"]
        bcc_sens = val_metrics["per_class"]["bcc"]["sensitivity"]
        auc = val_metrics["macro_roc_auc"]

        logger.info(
            f"Epoch {epoch}/{epochs} | Loss: {train_loss:.4f} | "
            f"Bal Acc: {b_acc:.4f} | Macro F1: {macro_f1:.4f} | ROC-AUC: {auc:.4f} | "
            f"Sens [MEL: {mel_sens:.2f}, BCC: {bcc_sens:.2f}, AK/SCC: {ak_sens:.2f}]"
        )

        if b_acc > best_score:
            best_score = b_acc
            best_val_metrics = val_metrics
            ckpt_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "balanced_accuracy": best_score,
            }
            ckpt_path = out_dir / f"best_cdss_model_fold{fold_idx}.pt"
            with open(ckpt_path, "wb") as f:
                torch.save(ckpt_payload, f)
            logger.info(f"✨ Saved Best Checkpoint -> {ckpt_path} (Balanced Acc: {best_score:.4f})")

    log_dir = project_root / "experiments/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "training_metrics_report.json", "w") as f:
        json.dump(best_val_metrics or val_metrics, f, indent=2)
    logger.info("✅ Training & Validation Complete! Report saved to experiments/logs/training_metrics_report.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_train_batches", type=int, default=140)
    args = parser.parse_args()
    run_experiment(epochs=args.epochs, batch_size=args.batch_size, max_train_batches=args.max_train_batches)
