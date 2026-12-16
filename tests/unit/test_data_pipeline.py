"""
Unit Tests for Phase 1 Data Pipeline — Skin Cancer CDSS
Tests split generation, data leakage prevention, dataset loading, and augmentations.
"""

import tempfile
from pathlib import Path
from typing import Dict, List, cast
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
            fold_dict = cast(Dict[str, List[str]], fold_data)
            train_imgs = fold_dict["train"]
            val_imgs = fold_dict["val"]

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


def test_multidomain_dataset_and_9class_model():
    """Verifies MultiDomainSkinDataset 9-class loader and 9-class SkinCancerCDSSModel shapes."""
    from src.data.multidomain_dataset import MultiDomainSkinDataset, MULTIDOMAIN_CLASSES
    from src.classification.model import SkinCancerCDSSModel
    from src.uncertainty.clinical_differential import calibrate_clinical_probabilities

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        rows = []
        for idx, dx in enumerate(MULTIDOMAIN_CLASSES):
            img_path = root / f"sample_{idx}.jpg"
            Image.fromarray(np.uint8(np.random.rand(64, 64, 3) * 255)).save(img_path)
            rows.append({
                "image_id": f"id_{idx}",
                "group_id": f"grp_{idx}",
                "dataset": "pad_ufes_20" if idx % 2 == 0 else "fitzpatrick17k",
                "modality": "clinical",
                "dx": dx,
                "age": 55.0,
                "sex": "female",
                "localization": "face",
                "image_path": f"sample_{idx}.jpg",
            })

        df = pd.DataFrame(rows)
        ds = MultiDomainSkinDataset(df, root, transform=get_val_transforms(img_size=(224, 224)))
        assert len(ds) == 9
        s0 = ds[0]
        assert s0["image"].shape == (3, 224, 224)
        assert s0["metadata"].shape == (18,)
        assert int(s0["label"]) == 0

        model = SkinCancerCDSSModel(num_classes=9, pretrained=False, enable_segmentation=True)
        model.eval()
        imgs = torch.stack([ds[0]["image"], ds[7]["image"]])
        metas = torch.stack([ds[0]["metadata"], ds[7]["metadata"]])
        with torch.no_grad():
            out = model(imgs, metas, return_segmentation=False)
            tta = model.predict_tta(imgs[:1], metas[:1])
        assert out["logits"].shape == (2, 9)
        assert tta["probs"].shape == (1, 9)

        raw = np.full(9, 1.0 / 9.0, dtype=np.float64)
        raw[7] = 0.45  # scc
        raw /= raw.sum()
        biomarkers = {
            "erythema_index": 0.25,
            "violaceous_index": 0.05,
            "hyperkeratosis_index": 0.30,
            "melanin_heterogeneity": 0.12,
            "nodular_sheen_index": 0.02,
            "red_dominance": 0.50,
            "dark_core_frac": 0.005,
            "contrast_delta_e": 22.0,
            "contrast_delta_l": 12.0,
            "is_non_lesional": False,
            "is_face_portrait": False,
            "is_rash": False,
            "is_limb_silhouette": False,
        }
        cal, analysis = calibrate_clinical_probabilities(
            raw, biomarkers, MULTIDOMAIN_CLASSES, is_custom_upload=True, localization="face"
        )
        assert cal.shape == (9,)
        assert np.isclose(cal.sum(), 1.0, atol=1e-5)
        assert analysis["is_scc_primary"] is True


def test_filename_invariance_no_leakage():
    """Guarantees identical pixels & probabilities produce identical predictions regardless of filename."""
    from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES
    from src.uncertainty.clinical_differential import calibrate_clinical_probabilities

    raw = np.array([0.10, 0.25, 0.08, 0.05, 0.20, 0.12, 0.05, 0.10, 0.05], dtype=np.float64)
    biomarkers = {
        "erythema_index": 0.20,
        "violaceous_index": 0.05,
        "hyperkeratosis_index": 0.18,
        "melanin_heterogeneity": 0.16,
        "nodular_sheen_index": 0.03,
        "red_dominance": 0.42,
        "dark_core_frac": 0.008,
        "contrast_delta_e": 18.0,
        "contrast_delta_l": 10.0,
        "is_non_lesional": False,
        "is_face_portrait": False,
        "is_rash": False,
        "is_limb_silhouette": False,
    }
    cal_a, ana_a = calibrate_clinical_probabilities(
        raw, biomarkers, MULTIDOMAIN_CLASSES, is_custom_upload=True, filename="melanoma_cancer_bcc_scc.jpg", localization="face"
    )
    cal_b, ana_b = calibrate_clinical_probabilities(
        raw, biomarkers, MULTIDOMAIN_CLASSES, is_custom_upload=True, filename="0.jpg", localization="face"
    )
    assert np.array_equal(cal_a, cal_b), "Probabilities must never depend on filename!"
    assert ana_a["display_title"] == ana_b["display_title"], "Diagnosis must never depend on filename!"
    assert ana_a["is_scc_primary"] == ana_b["is_scc_primary"]
    assert ana_a["is_mcc_alert"] == ana_b["is_mcc_alert"]
