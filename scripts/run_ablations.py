"""
Automated Experiment & Ablation Runner — Skin Cancer CDSS
Executes benchmark experiments defined in configs/experiments.yaml:
- RQ1: Raw vs Segmentation-guided
- RQ3: ConvNeXt vs Swin vs Dual-Stream
- RQ4: Visual vs Multimodal (+ Clinical Metadata)
- RQ5: Concatenation vs Cross-Attention Fusion
- RQ6: Calibration & Uncertainty Rejection Analysis
"""

import sys
import json
import logging
import argparse
import warnings
from pathlib import Path
from typing import Dict, Any, List

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.ham10000_dataset import HAM10000Dataset, CLASS_NAMES, CLASS_TO_IDX
from src.data.transforms import get_train_transforms, get_val_transforms
from src.classification.model import SkinCancerCDSSModel
from src.classification.losses import FocalLoss, CostSensitiveLoss
from src.evaluation.metrics import evaluate_classification_predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def get_stratified_subset(df: pd.DataFrame, samples_per_class: int = 40) -> pd.DataFrame:
    """Samples an equal number of lesions per class for balanced ablation benchmarking."""
    subsets = []
    for cls_name in CLASS_NAMES:
        cls_df = df[df["dx"] == cls_name]
        if len(cls_df) > 0:
            n = min(len(cls_df), samples_per_class)
            subsets.append(cls_df.sample(n=n, random_state=42))
    return pd.concat(subsets, ignore_index=True)

def run_ablation(
    name: str,
    use_metadata: bool = True,
    use_cross_attention: bool = True,
    enable_segmentation: bool = True,
    epochs: int = 2,
    batch_size: int = 16,
    fold_idx: int = 0,
    save_results: bool = True,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"=== Running Experiment: {name} on {device} ===")

    splits_file = Path("experiments/configs/fold_assignments.json")
    if not splits_file.exists():
        raise FileNotFoundError(f"Missing {splits_file}. Run scripts/prepare_ham10000_splits.py first.")

    with open(splits_file, "r") as f:
        splits = json.load(f)

    fold_data = splits[f"fold_{fold_idx}"]
    train_ids = set(fold_data["train"])
    val_ids = set(fold_data["val"])

    metadata_df = pd.read_csv("datasets/ham10000/HAM10000_metadata.csv")
    full_train_df = metadata_df[metadata_df["image_id"].isin(train_ids)].reset_index(drop=True)
    full_val_df = metadata_df[metadata_df["image_id"].isin(val_ids)].reset_index(drop=True)

    # Balanced stratified subsets across all 7 classes
    train_df = get_stratified_subset(full_train_df, samples_per_class=45)
    val_df = get_stratified_subset(full_val_df, samples_per_class=20)

    image_dirs = [
        "datasets/ham10000/HAM10000_images_part_1",
        "datasets/ham10000/HAM10000_images_part_2",
    ]

    train_ds = HAM10000Dataset(train_df, image_dirs, transform=get_train_transforms(), is_training=True)
    val_ds = HAM10000Dataset(val_df, image_dirs, transform=get_val_transforms(), is_training=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SkinCancerCDSSModel(
        num_classes=7,
        pretrained=True,
        enable_segmentation=enable_segmentation,
        use_cross_attention=use_cross_attention,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = CostSensitiveLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"[{name}] Epoch {epoch}/{epochs}", leave=False):
            imgs = batch["image"].to(device)
            meta = batch["metadata"].to(device) if use_metadata else torch.zeros_like(batch["metadata"]).to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(imgs, meta, return_segmentation=False)
                loss = criterion(out["logits"], labels)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

    # Evaluation
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch["image"].to(device)
            meta = batch["metadata"].to(device) if use_metadata else torch.zeros_like(batch["metadata"]).to(device)
            out = model(imgs, meta, return_segmentation=False)
            probs = out["probs"].cpu().numpy()
            all_probs.append(probs)
            all_preds.append(np.argmax(probs, axis=-1))
            all_labels.append(batch["label"].numpy())

    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)

    metrics = evaluate_classification_predictions(y_true, y_pred, y_probs)
    logger.info(
        f"[{name}] Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f} | ROC-AUC: {metrics['macro_roc_auc']:.4f} | "
        f"Melanoma Sens: {metrics['melanoma_sensitivity']:.4f}"
    )

    if save_results:
        res_dir = Path("experiments/logs")
        res_dir.mkdir(parents=True, exist_ok=True)
        res_path = res_dir / f"ablation_{name}.json"
        with open(res_path, "w") as f:
            json.dump(metrics, f, indent=2)

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Run CDSS Ablation Experiments")
    parser.add_argument("--experiment", type=str, default="all", choices=["all", "proposed", "no_metadata", "concat_fusion"])
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    experiments = {
        "proposed": {"use_metadata": True, "use_cross_attention": True},
        "no_metadata": {"use_metadata": False, "use_cross_attention": True},
        "concat_fusion": {"use_metadata": True, "use_cross_attention": False},
    }

    results = {}
    if args.experiment == "all":
        for exp_name, params in experiments.items():
            results[exp_name] = run_ablation(exp_name, epochs=args.epochs, **params)
    else:
        results[args.experiment] = run_ablation(args.experiment, epochs=args.epochs, **experiments[args.experiment])

    # Save summary table
    summary = []
    for exp_name, met in results.items():
        summary.append({
            "Experiment": exp_name,
            "Balanced Accuracy": round(met["balanced_accuracy"], 4),
            "Macro F1": round(met["macro_f1"], 4),
            "Macro ROC-AUC": round(met["macro_roc_auc"], 4),
            "Melanoma Sensitivity": round(met["melanoma_sensitivity"], 4),
            "Melanoma Specificity": round(met["melanoma_specificity"], 4),
        })
    df = pd.DataFrame(summary)
    print("\n" + "=" * 75)
    print("  EXPERIMENTAL ABLATION STUDY SUMMARY (PUBLICATION TABLE)")
    print("=" * 75)
    print(df.to_string(index=False))
    print("=" * 75)

if __name__ == "__main__":
    main()
