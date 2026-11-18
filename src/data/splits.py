"""
Dataset Splitting Module — Skin Cancer CDSS
Provides leakage-free 5-fold Stratified Group Cross-Validation.
Ensures all images belonging to the same lesion_id remain in the same fold.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)

def create_stratified_group_splits(
    metadata_df: pd.DataFrame,
    n_folds: int = 5,
    random_seed: int = 42,
    group_col: str = "lesion_id",
    stratify_col: str = "dx",
    output_json_path: str = "experiments/configs/fold_assignments.json",
) -> Dict[str, List[str]]:
    """
    Creates leakage-free 5-fold stratified group split assignments.
    
    Returns a dictionary:
    {
        "fold_0": {"train": [image_ids...], "val": [image_ids...]},
        "fold_1": ...
    }
    """
    logger.info(f"Creating {n_folds}-fold Stratified Group splits (group='{group_col}', stratify='{stratify_col}')...")

    # Step 1: Group by lesion_id and extract primary diagnosis for each lesion
    lesion_df = metadata_df.groupby(group_col).first().reset_index()
    
    # Step 2: Perform StratifiedKFold on unique lesion_ids
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    
    lesion_fold_map = {}
    for fold_idx, (_, val_idx) in enumerate(skf.split(lesion_df, lesion_df[stratify_col])):
        val_lesions = set(lesion_df.iloc[val_idx][group_col])
        for l_id in val_lesions:
            lesion_fold_map[l_id] = fold_idx

    # Step 3: Map fold assignment back to all images in metadata_df
    metadata_df["fold"] = metadata_df[group_col].map(lesion_fold_map)

    # Step 4: Build fold assignments dictionary
    splits = {}
    for fold in range(n_folds):
        val_images = metadata_df[metadata_df["fold"] == fold]["image_id"].tolist()
        train_images = metadata_df[metadata_df["fold"] != fold]["image_id"].tolist()
        
        # Verify zero leakage
        train_lesions = set(metadata_df[metadata_df["image_id"].isin(train_images)][group_col])
        val_lesions = set(metadata_df[metadata_df["image_id"].isin(val_images)][group_col])
        overlap = train_lesions.intersection(val_lesions)
        assert len(overlap) == 0, f"DATA LEAKAGE DETECTED in Fold {fold}: {len(overlap)} overlapping lesions!"

        splits[f"fold_{fold}"] = {
            "train": train_images,
            "val": val_images
        }

    # Step 5: Save assignments to JSON
    if output_json_path:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(splits, f, indent=2)
        logger.info(f"Fold assignments saved successfully to {out_path}")

    return splits

def load_splits(json_path: str = "experiments/configs/fold_assignments.json") -> Dict[str, Dict[str, List[str]]]:
    """Loads saved fold assignments from JSON file."""
    with open(json_path, "r") as f:
        return json.load(f)
