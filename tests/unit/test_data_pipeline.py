"""
Unit Tests for Phase 1 Data Pipeline — Skin Cancer CDSS
Tests split generation, data leakage prevention, dataset loading, and augmentations.
"""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import pytest

from src.data.splits import create_stratified_group_splits
from src.data.transforms import get_train_transforms, get_val_transforms
from src.data.ham10000_dataset import HAM10000Dataset, CLASS_NAMES

@pytest.fixture
def dummy_metadata_df():
    """Generates synthetic HAM10000 metadata dataframe with lesions having multiple images."""
    data = []
    classes = CLASS_NAMES
    for i in range(100):
        lesion_id = f"HAM_000{i // 2}"  # 2 images per lesion_id
        image_id = f"ISIC_000{i}"
        dx = classes[i % len(classes)]
        age = 30.0 + (i % 50)
        sex = "male" if i % 2 == 0 else "female"
        localization = "back" if i % 3 == 0 else "face"
        data.append({
            "lesion_id": lesion_id,
            "image_id": image_id,
            "dx": dx,
            "dx_type": "histo",
            "age": age,
            "sex": sex,
            "localization": localization
        })
    return pd.DataFrame(data)

def test_stratified_group_splits_zero_leakage(dummy_metadata_df):
    """Verifies that no lesion_id appears in both train and validation sets for any fold."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        json_path = str(Path(tmp_dir) / "fold_assignments.json")
        splits = create_stratified_group_splits(
            metadata_df=dummy_metadata_df,
            n_folds=5,
            random_seed=42,
            output_json_path=json_path
        )

        assert len(splits) == 5, "Should generate exactly 5 folds"

        for fold_key, fold_data in splits.items():
            train_imgs = fold_data["train"]
            val_imgs = fold_data["val"]

            train_lesions = set(dummy_metadata_df[dummy_metadata_df["image_id"].isin(train_imgs)]["lesion_id"])
            val_lesions = set(dummy_metadata_df[dummy_metadata_df["image_id"].isin(val_imgs)]["lesion_id"])

            overlap = train_lesions.intersection(val_lesions)
            assert len(overlap) == 0, f"Data leakage detected in {fold_key}: {overlap}"

def test_ham10000_dataset_output_shapes(dummy_metadata_df):
    """Verifies image and metadata dimensions in dataset output."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_dir = Path(tmp_dir) / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        # Create dummy JPG images
        for img_id in dummy_metadata_df["image_id"]:
            img = Image.fromarray(np.uint8(np.random.rand(100, 100, 3) * 255))
            img.save(img_dir / f"{img_id}.jpg")

        transforms = get_train_transforms(img_size=(224, 224))
        dataset = HAM10000Dataset(
            metadata_df=dummy_metadata_df,
            image_dirs=[img_dir],
            transform=transforms,
            is_training=True
        )

        assert len(dataset) == 100
        sample = dataset[0]

        assert "image" in sample
        assert "metadata" in sample
        assert "label" in sample
        assert sample["image"].shape == (3, 224, 224)
        assert sample["metadata"].shape == (18,)  # 1 (age) + 3 (sex) + 14 (loc)
        assert isinstance(sample["label"], torch.Tensor)
