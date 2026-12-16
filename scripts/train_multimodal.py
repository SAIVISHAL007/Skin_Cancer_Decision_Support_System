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
from typing import Dict, Any, Sequence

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
from src.data.multidomain_dataset import MultiDomainSkinDataset, MULTIDOMAIN_CLASSES, MULTIDOMAIN_TO_IDX
from src.data.transforms import get_train_transforms, get_val_transforms
from src.classification.model import SkinCancerCDSSModel
from src.classification.losses import FocalLoss
from src.segmentation.losses import CombinedDiceBCELoss
from src.evaluation.metrics import evaluate_classification_predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def create_malignancy_boosted_sampler(
    df: pd.DataFrame,
    samples_per_epoch: int = 3200,
    class_names: Sequence[str] = CLASS_NAMES,
    class_to_idx: Dict[str, int] = CLASS_TO_IDX,
    domain_balanced: bool = False,
) -> WeightedRandomSampler:
    """
    Creates a tempered class-balanced WeightedRandomSampler (power=0.74) with priority boost
    on malignant / pre-malignant categories. When domain_balanced=True, also applies
    inverse-sqrt dataset weighting so smaller clinical datasets (PAD-UFES-20, ISIC-9,
    Derm7pt) contribute fairly alongside HAM10000 and Fitzpatrick17k.
    """
    labels = df["dx"].map(class_to_idx).values
    class_counts = np.bincount(labels, minlength=len(class_names)).astype(np.float64)
    class_weights = np.power(1.0 / np.maximum(class_counts, 1.0), 0.74)

    for cancer_cls in ["akiec", "ak", "bcc", "mel"]:
        if cancer_cls in class_to_idx:
            class_weights[class_to_idx[cancer_cls]] *= 1.25
    if "scc" in class_to_idx:
        class_weights[class_to_idx["scc"]] *= 1.45
    if "rash" in class_to_idx:
        class_weights[class_to_idx["rash"]] *= 0.85

    sample_weights = class_weights[labels]
    if domain_balanced and "dataset" in df.columns:
        ds_counts = df["dataset"].value_counts().to_dict()
        ds_w = np.array([1.0 / np.sqrt(max(1.0, float(ds_counts[d]))) for d in df["dataset"]], dtype=np.float64)
        ds_w /= max(1e-8, ds_w.mean())
        sample_weights = sample_weights * ds_w

    return WeightedRandomSampler(
        weights=sample_weights.tolist(),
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
    class_names: Sequence[str] = CLASS_NAMES,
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

    metrics = evaluate_classification_predictions(y_true, y_pred, y_probs, class_names=list(class_names))
    return metrics

def run_experiment(
    fold_idx: int = 0,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 2.5e-4,
    max_train_batches: int = 140,
    save_dir: str = "experiments/checkpoints",
    multi_domain: bool = False,
    save_name: str = "",
    warm_start: str = "",
    domain_balanced: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    mode_label = "9-Class Multi-Domain" if multi_domain else f"7-Class HAM10000 Fold {fold_idx}"
    logger.info(f"🚀 Initiating High-Accuracy Multimodal Training on {device} ({mode_label})")

    project_root = Path(__file__).resolve().parent.parent

    if multi_domain:
        manifest_path = project_root / "experiments/configs/multidomain_manifest.csv"
        if not manifest_path.exists():
            logger.error(f"Manifest {manifest_path} missing. Run prepare_multidomain_splits.py first!")
            sys.exit(1)
        manifest_df = pd.read_csv(manifest_path)
        train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
        val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
        assert len(set(train_df["source_image_id"]) & set(val_df["source_image_id"])) == 0, "ID leakage!"
        assert len(set(train_df["group_id"]) & set(val_df["group_id"])) == 0, "Group leakage!"

        active_classes = list(MULTIDOMAIN_CLASSES)
        active_to_idx = dict(MULTIDOMAIN_TO_IDX)
        train_ds = MultiDomainSkinDataset(train_df, project_root, transform=get_train_transforms(), is_training=True)
        val_ds = MultiDomainSkinDataset(val_df, project_root, transform=get_val_transforms(), is_training=False)
    else:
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

        assert len(train_ids & val_ids) == 0, "Data leakage detected: overlapping image_id!"
        assert len(set(train_df["lesion_id"]) & set(full_val_df["lesion_id"])) == 0, "Data leakage detected: overlapping lesion_id!"
        val_df = full_val_df

        image_dirs = [
            str(project_root / "datasets/ham10000/HAM10000_images_part_1"),
            str(project_root / "datasets/ham10000/HAM10000_images_part_2"),
        ]
        active_classes = list(CLASS_NAMES)
        active_to_idx = dict(CLASS_TO_IDX)
        train_ds = HAM10000Dataset(train_df, image_dirs, transform=get_train_transforms(), is_training=True)
        val_ds = HAM10000Dataset(val_df, image_dirs, transform=get_val_transforms(), is_training=False)

    samples_per_epoch = max_train_batches * batch_size
    sampler = create_malignancy_boosted_sampler(
        train_df,
        samples_per_epoch=samples_per_epoch,
        class_names=active_classes,
        class_to_idx=active_to_idx,
        domain_balanced=domain_balanced,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    logger.info(f"Dataset Ready: {samples_per_epoch} Balanced+Malignancy-Boosted Train samples/epoch ({max_train_batches} batches), {len(val_ds)} Val samples.")

    # Initialize Model (warm-start from existing checkpoint if provided)
    use_pretrained = not bool(warm_start)
    model = SkinCancerCDSSModel(num_classes=len(active_classes), pretrained=use_pretrained, enable_segmentation=True)
    if warm_start:
        ws_path = Path(warm_start) if Path(warm_start).is_absolute() else (project_root / warm_start)
        ws_ckpt = torch.load(ws_path, map_location="cpu", weights_only=False)
        ws_state = ws_ckpt["model_state_dict"] if "model_state_dict" in ws_ckpt else ws_ckpt
        model.load_state_dict(ws_state, strict=False)
        model.has_support_bank.fill_(0)
        logger.info(f"🔥 Warm-started weights from {ws_path} (support bank cleared for fine-tuning)")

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

    # Priority class weights inside FocalLoss for AK/SCC, BCC, MEL, DF (tempered on RASH to prevent cancer absorption)
    if multi_domain:
        cls_weights = torch.tensor([1.25, 1.25, 1.0, 1.25, 1.35, 0.90, 1.00, 1.45, 0.85], dtype=torch.float32, device=device)
    else:
        cls_weights = torch.tensor([1.25, 1.20, 1.0, 0.85, 1.30, 0.90, 0.95], dtype=torch.float32, device=device)
    cls_criterion = FocalLoss(gamma=1.2, weight=cls_weights)
    seg_criterion = CombinedDiceBCELoss()

    best_score = -1.0
    best_val_metrics: Dict[str, Any] = {}
    val_metrics: Dict[str, Any] = {}
    out_dir = project_root / save_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ak_key = "ak" if multi_domain else "akiec"
    ckpt_filename = save_name or ("best_cdss_multidomain_9class.pt" if multi_domain else f"best_cdss_model_fold{fold_idx}.pt")

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, scaler, cls_criterion, seg_criterion, device, max_batches=max_train_batches
        )
        val_metrics = evaluate_model(model, val_loader, device, class_names=active_classes)
        scheduler.step()

        macro_f1 = val_metrics["macro_f1"]
        b_acc = val_metrics["balanced_accuracy"]
        mel_sens = val_metrics["melanoma_sensitivity"]
        ak_sens = val_metrics["per_class"][ak_key]["sensitivity"]
        bcc_sens = val_metrics["per_class"]["bcc"]["sensitivity"]
        scc_sens = val_metrics["per_class"]["scc"]["sensitivity"] if "scc" in val_metrics["per_class"] else -1.0
        df_sens = val_metrics["per_class"]["df"]["sensitivity"]
        auc = val_metrics["macro_roc_auc"]

        extra = f", SCC: {scc_sens:.2f}, DF: {df_sens:.2f}" if scc_sens >= 0 else f", DF: {df_sens:.2f}"
        logger.info(
            f"Epoch {epoch}/{epochs} | Loss: {train_loss:.4f} | "
            f"Bal Acc: {b_acc:.4f} | Macro F1: {macro_f1:.4f} | ROC-AUC: {auc:.4f} | "
            f"Sens [MEL: {mel_sens:.2f}, BCC: {bcc_sens:.2f}, AK: {ak_sens:.2f}{extra}]"
        )

        if b_acc > best_score:
            best_score = b_acc
            best_val_metrics = val_metrics
            ckpt_payload = {
                "epoch": epoch,
                "num_classes": len(active_classes),
                "class_names": active_classes,
                "multi_domain": multi_domain,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "balanced_accuracy": best_score,
            }
            ckpt_path = out_dir / ckpt_filename
            with open(ckpt_path, "wb") as f:
                torch.save(ckpt_payload, f)
            logger.info(f"✨ Saved Best Checkpoint -> {ckpt_path} (Balanced Acc: {best_score:.4f})")

    log_dir = project_root / "experiments/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    report_name = "multidomain_training_report.json" if multi_domain else "training_metrics_report.json"
    with open(log_dir / report_name, "w") as f:
        json.dump(best_val_metrics or val_metrics, f, indent=2)
    logger.info(f"✅ Training & Validation Complete! Report saved to experiments/logs/{report_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--max_train_batches", type=int, default=140)
    parser.add_argument("--multi-domain", action="store_true")
    parser.add_argument("--domain_balanced", action="store_true")
    parser.add_argument("--warm_start", type=str, default="")
    parser.add_argument("--save_name", type=str, default="")
    args = parser.parse_args()
    run_experiment(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_train_batches=args.max_train_batches,
        multi_domain=args.multi_domain,
        save_name=args.save_name,
        warm_start=args.warm_start,
        domain_balanced=args.domain_balanced,
    )
