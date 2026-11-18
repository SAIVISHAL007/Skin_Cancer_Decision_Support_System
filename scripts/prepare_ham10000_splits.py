"""
HAM10000 5-Fold Stratified Group Split Generator — Skin Cancer CDSS
Reads metadata CSV and creates leakage-free 5-fold assignments.
"""

import sys
import logging
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src.data.splits import create_stratified_group_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def prepare_splits(
    metadata_path: str = "datasets/ham10000/HAM10000_metadata.csv",
    output_path: str = "experiments/configs/fold_assignments.json",
):
    path = Path(metadata_path)
    if not path.exists():
        logger.error(f"Metadata file not found at {metadata_path}")
        sys.exit(1)

    logger.info(f"Loading metadata from {metadata_path}...")
    df = pd.read_csv(path)
    logger.info(f"Total samples: {len(df)}, Total unique lesions: {df['lesion_id'].nunique()}")

    splits = create_stratified_group_splits(
        metadata_df=df,
        n_folds=5,
        random_seed=42,
        group_col="lesion_id",
        stratify_col="dx",
        output_json_path=output_path,
    )

    logger.info("Fold distribution check:")
    for fold, data in splits.items():
        logger.info(f"  {fold}: Train={len(data['train'])} images, Val={len(data['val'])} images")

if __name__ == "__main__":
    prepare_splits()
