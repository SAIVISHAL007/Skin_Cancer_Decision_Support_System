"""
Dataset Downloader for Skin Cancer CDSS
Downloads HAM10000 dataset from Kaggle and verifies file structure.
"""

import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def download_ham10000(target_dir: str = "datasets/ham10000"):
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    metadata_file = target_path / "HAM10000_metadata.csv"
    if metadata_file.exists():
        logger.info(f"HAM10000 dataset already exists at {target_path}")
        return

    logger.info("Downloading HAM10000 dataset from Kaggle (kmader/skin-cancer-mnist-ham10000)...")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        # Download dataset zip file
        zip_path = target_path / "skin-cancer-mnist-ham10000.zip"
        api.dataset_download_files("kmader/skin-cancer-mnist-ham10000", path=str(target_path), unzip=True)
        logger.info("Download & unzip completed successfully!")

    except Exception as e:
        logger.error(f"Failed to download dataset via Kaggle API: {e}")
        sys.exit(1)

if __name__ == "__main__":
    download_ham10000()
