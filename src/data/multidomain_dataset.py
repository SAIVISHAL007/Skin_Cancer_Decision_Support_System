"""
PyTorch Dataset Implementation for Multi-Domain Skin Cancer CDSS.
Unifies HAM10000, PAD-UFES-20, ISIC 9-Class, Derm7pt, and Fitzpatrick17k
with a 9-class taxonomy (separating AK vs SCC and adding inflammatory rash).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import albumentations as A
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.ham10000_dataset import LOCALIZATION_CAT, SEX_CAT

MULTIDOMAIN_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc", "scc", "rash"]
MULTIDOMAIN_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(MULTIDOMAIN_CLASSES)}


class MultiDomainSkinDataset(Dataset):
    """
    Multi-domain dataset supporting dermoscopic + clinical images and 18-D metadata.
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        project_root: Union[str, Path],
        transform: Optional[A.Compose] = None,
        is_training: bool = False,
        classes: Sequence[str] = MULTIDOMAIN_CLASSES,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.project_root = Path(project_root)
        self.transform = transform
        self.is_training = is_training
        self.classes = list(classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        if "dx" in self.df.columns:
            self.df["label"] = [self.class_to_idx.get(str(x), 0) for x in self.df["dx"]]

        self.metadata_features = self._encode_metadata()

    def _encode_metadata(self) -> np.ndarray:
        """One-hot encodes categorical metadata and normalizes age -> 18-D vector."""
        n_samples = len(self.df)

        age_series = self.df["age"] if "age" in self.df.columns else pd.Series([45.0] * n_samples)
        age = np.asarray(age_series.fillna(45.0), dtype=np.float32).reshape(-1, 1) / 100.0

        sex_series = self.df["sex"] if "sex" in self.df.columns else pd.Series(["unknown"] * n_samples)
        sex_col = sex_series.fillna("unknown").astype(str).str.lower().tolist()
        sex_oh = np.zeros((n_samples, len(SEX_CAT)), dtype=np.float32)
        for i, s in enumerate(sex_col):
            idx = SEX_CAT.index(s) if s in SEX_CAT else SEX_CAT.index("unknown")
            sex_oh[i, idx] = 1.0

        loc_series = (
            self.df["localization"] if "localization" in self.df.columns else pd.Series(["unknown"] * n_samples)
        )
        loc_col = loc_series.fillna("unknown").astype(str).str.lower().tolist()
        loc_oh = np.zeros((n_samples, len(LOCALIZATION_CAT)), dtype=np.float32)
        for i, loc in enumerate(loc_col):
            idx = LOCALIZATION_CAT.index(loc) if loc in LOCALIZATION_CAT else LOCALIZATION_CAT.index("unknown")
            loc_oh[i, idx] = 1.0

        return np.hstack([age, sex_oh, loc_oh]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.df.iloc[index]
        raw_path = Path(str(row["image_path"]))
        img_path = raw_path if raw_path.is_absolute() else (self.project_root / raw_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        rgb_np = np.array(Image.open(img_path).convert("RGB"))
        image_out: Any = rgb_np
        if self.transform is not None:
            image_out = self.transform(image=rgb_np)["image"]

        metadata = torch.tensor(self.metadata_features[index], dtype=torch.float32)
        sample: Dict[str, Any] = {
            "image": image_out,
            "metadata": metadata,
            "image_id": str(row["image_id"]),
            "lesion_id": str(row.get("group_id", row["image_id"])),
            "dataset": str(row.get("dataset", "unknown")),
            "modality": str(row.get("modality", "clinical")),
        }
        if "label" in row and pd.notna(row["label"]):
            sample["label"] = torch.tensor(int(row["label"]), dtype=torch.long)
        return sample
