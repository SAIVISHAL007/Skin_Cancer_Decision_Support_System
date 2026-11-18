"""
Data management module for Skin Cancer CDSS.
Includes datasets, dataloaders, splitting strategies, and data augmentations.
"""

from .splits import create_stratified_group_splits, load_splits
from .transforms import get_train_transforms, get_val_transforms, apply_color_constancy, preprocess_clinical_image
from .ham10000_dataset import HAM10000Dataset

__all__ = [
    "create_stratified_group_splits",
    "load_splits",
    "get_train_transforms",
    "get_val_transforms",
    "apply_color_constancy",
    "preprocess_clinical_image",
    "HAM10000Dataset",
]
