"""
PyTorch Dataset Implementation for HAM10000 — Skin Cancer CDSS
Supports multimodal inputs: dermoscopic image + demographic & clinical metadata.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A

# Diagnostic Classes Mapping
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Metadata categorical mappings
LOCALIZATION_CAT = [
    "abdomen", "back", "chest", "ear", "face", "foot",
    "genital", "hand", "lower extremity", "neck", "scalp", "trunk", "unknown", "upper extremity"
]
SEX_CAT = ["male", "female", "unknown"]


class HAM10000Dataset(Dataset):
    """
    HAM10000 Dataset supporting multi-modal inputs (Image + Metadata).
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        image_dirs: Sequence[Union[str, Path]],
        transform: Optional[A.Compose] = None,
        is_training: bool = False,
    ):
        self.df = metadata_df.reset_index(drop=True)
        self.image_dirs = [Path(d) for d in image_dirs]
        self.transform = transform
        self.is_training = is_training

        # Index image paths by image_id
        self.image_path_map: Dict[str, Path] = {}
        self._index_image_files()

        # Encode diagnosis label
        if "dx" in self.df.columns:
            self.df["label"] = [CLASS_TO_IDX.get(str(x), 0) for x in self.df["dx"]]

        # Precompute metadata vectors (normalized age + one-hot sex & localization)
        self.metadata_features = self._encode_metadata()

    def _index_image_files(self) -> None:
        """Builds quick lookup dictionary mapping image_id to file path."""
        for d in self.image_dirs:
            if d.exists():
                for f in d.glob("*.jpg"):
                    img_id = f.stem
                    self.image_path_map[img_id] = f

    def _encode_metadata(self) -> np.ndarray:
        """One-hot encodes categorical metadata and normalizes continuous features."""
        n_samples = len(self.df)

        # 1. Normalized Age (fill missing with median ~45)
        age = np.asarray(self.df["age"].fillna(45.0), dtype=np.float32).reshape(-1, 1) / 100.0

        # 2. Sex One-Hot (3 classes)
        sex_col = self.df["sex"].fillna("unknown").astype(str).str.lower().tolist()
        sex_oh = np.zeros((n_samples, len(SEX_CAT)), dtype=np.float32)
        for i, s in enumerate(sex_col):
            idx = SEX_CAT.index(s) if s in SEX_CAT else SEX_CAT.index("unknown")
            sex_oh[i, idx] = 1.0

        # 3. Localization One-Hot (14 classes)
        loc_col = self.df["localization"].fillna("unknown").astype(str).str.lower().tolist()
        loc_oh = np.zeros((n_samples, len(LOCALIZATION_CAT)), dtype=np.float32)
        for i, loc in enumerate(loc_col):
            idx = LOCALIZATION_CAT.index(loc) if loc in LOCALIZATION_CAT else LOCALIZATION_CAT.index("unknown")
            loc_oh[i, idx] = 1.0

        # Concatenate features: age (1) + sex (3) + loc (14) = 18 features
        return np.hstack([age, sex_oh, loc_oh]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.df.iloc[index]
        img_id = str(row["image_id"])

        img_path = self.image_path_map.get(img_id)
        if img_path is None or not img_path.exists():
            raise FileNotFoundError(f"Image ID '{img_id}' not found in specified image directories.")

        # Load image (RGB)
        rgb_np = np.array(Image.open(img_path).convert("RGB"))
        image_out: Any = rgb_np

        # Apply Albumentations transform
        if self.transform is not None:
            augmented = self.transform(image=rgb_np)
            image_out = augmented["image"]

        metadata = torch.tensor(self.metadata_features[index], dtype=torch.float32)

        sample: Dict[str, Any] = {
            "image": image_out,
            "metadata": metadata,
            "image_id": img_id,
            "lesion_id": str(row["lesion_id"]),
        }

        if "label" in row and pd.notna(row["label"]):
            sample["label"] = torch.tensor(int(row["label"]), dtype=torch.long)

        return sample
