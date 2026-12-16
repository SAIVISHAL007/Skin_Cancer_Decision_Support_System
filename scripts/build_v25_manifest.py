"""
Build v2.5 Expanded Zero-Leakage Multi-Domain Manifest:
- Preserves exact train/val split of all 19,428 rows in v23_clinical_scc_manifest.csv (zero split contamination).
- Adds all downloaded non-overlapping ISIC Step-2 images from datasets/isic_step2/{dx}/*.jpg.
- Adds clinical photos from datasets/fitzpatrick17k across BCC, MEL, AK, VASC, DF, BKL, NV (2,135+ clinical images).
- Verifies 0 image_path overlap, 0 group_id overlap between train & val, and every file exists on disk.
Writes: experiments/configs/v25_expanded_manifest.csv
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_MANIFEST = PROJECT_ROOT / "experiments/configs/v23_clinical_scc_manifest.csv"
OUT_MANIFEST = PROJECT_ROOT / "experiments/configs/v25_expanded_manifest.csv"

FITZ_LABEL_MAP: Dict[str, str] = {
    "basal cell carcinoma": "bcc",
    "solid cystic basal cell carcinoma": "bcc",
    "basal cell carcinoma morpheiform": "bcc",
    "melanoma": "mel",
    "superficial spreading melanoma ssm": "mel",
    "malignant melanoma": "mel",
    "lentigo maligna": "mel",
    "actinic keratosis": "ak",
    "pyogenic granuloma": "vasc",
    "granuloma pyogenic": "vasc",
    "kaposi sarcoma": "vasc",
    "dermatofibroma": "df",
    "seborrheic keratosis": "bkl",
    "nevocytic nevus": "nv",
    "congenital nevus": "nv",
    "halo nevus": "nv",
    "becker nevus": "nv",
}


def deterministic_split(key: str, val_ratio: float = 0.2) -> str:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 1000) < int(round(val_ratio * 1000)) else "train"


def main() -> None:
    base_df = pd.read_csv(BASE_MANIFEST)
    existing_paths = set(base_df["image_path"].astype(str).tolist())
    existing_groups = set(base_df["group_id"].astype(str).tolist())
    print(f"Base manifest rows: {len(base_df)}")

    new_rows: List[Dict] = []

    # 1. Add datasets/isic_step2/{dx}/*.jpg
    step2_root = PROJECT_ROOT / "datasets/isic_step2"
    if step2_root.exists():
        for cls_dir in sorted(step2_root.iterdir()):
            if not cls_dir.is_dir():
                continue
            dx = cls_dir.name.lower()
            if dx not in {"ak", "bcc", "bkl", "df", "mel", "nv", "vasc", "scc", "rash"}:
                continue
            for img_p in sorted(cls_dir.glob("*.jpg")):
                rel = img_p.relative_to(PROJECT_ROOT).as_posix()
                if rel in existing_paths:
                    continue
                gid = f"isic_step2_{img_p.stem}"
                if gid in existing_groups:
                    continue
                existing_paths.add(rel)
                existing_groups.add(gid)
                new_rows.append(
                    {
                        "image_id": gid,
                        "source_image_id": img_p.stem,
                        "image_path": rel,
                        "dx": dx,
                        "orig_dx": dx,
                        "age": 55.0,
                        "sex": "unknown",
                        "localization": "unknown",
                        "dataset": "isic_step2",
                        "modality": "dermoscopy",
                        "group_id": gid,
                        "split": deterministic_split(gid, 0.2),
                    }
                )

    # 2. Add Fitzpatrick17k clinical lesion photos
    fitz_csv = PROJECT_ROOT / "datasets/fitzpatrick17k/New folder/fitzpatrick17k (1).csv"
    fitz_img_root = PROJECT_ROOT / "datasets/fitzpatrick17k/New folder/background removed"
    if fitz_csv.exists() and fitz_img_root.exists():
        fdf = pd.read_csv(fitz_csv)
        disk_files = {p.stem: p for p in fitz_img_root.rglob("*.jpg")}
        for _, row in fdf.iterrows():
            lbl = str(row.get("label", "")).strip().lower()
            dx = FITZ_LABEL_MAP.get(lbl)
            if dx is None:
                continue
            md5 = str(row.get("md5hash", "")).strip()
            p = disk_files.get(md5)
            if p is None:
                continue
            rel = p.relative_to(PROJECT_ROOT).as_posix()
            if rel in existing_paths:
                continue
            gid = f"fitz_{md5}"
            if gid in existing_groups:
                continue
            existing_paths.add(rel)
            existing_groups.add(gid)
            new_rows.append(
                {
                    "image_id": gid,
                    "source_image_id": md5,
                    "image_path": rel,
                    "dx": dx,
                    "orig_dx": lbl,
                    "age": 50.0,
                    "sex": "unknown",
                    "localization": "unknown",
                    "dataset": "fitzpatrick17k",
                    "modality": "clinical",
                    "group_id": gid,
                    "split": deterministic_split(gid, 0.2),
                }
            )

    new_df = pd.DataFrame(new_rows)
    full_df = pd.concat([base_df, new_df], ignore_index=True)

    # Strict zero-leakage verification
    train_groups = set(full_df[full_df["split"] == "train"]["group_id"].astype(str))
    val_groups = set(full_df[full_df["split"] == "val"]["group_id"].astype(str))
    overlap = train_groups & val_groups
    assert len(overlap) == 0, f"Group leakage detected: {len(overlap)}"
    train_sids = set(full_df[full_df["split"] == "train"]["source_image_id"].astype(str))
    val_sids = set(full_df[full_df["split"] == "val"]["source_image_id"].astype(str))
    assert len(train_sids & val_sids) == 0, "source_image_id leakage detected!"

    # Verify all paths exist
    missing = [p for p in full_df["image_path"].astype(str) if not (PROJECT_ROOT / p).exists()]
    assert len(missing) == 0, f"Missing files: {len(missing)} e.g. {missing[:3]}"

    full_df.to_csv(OUT_MANIFEST, index=False)
    print(f"Added {len(new_df)} new verified images -> Total {len(full_df)} rows saved to {OUT_MANIFEST}")
    print("Group overlap:", len(overlap))
    print("\nDataset x Split:")
    print(full_df.groupby(["dataset", "split"]).size().unstack(fill_value=0))
    print("\nClass x Split:")
    print(full_df.groupby(["dx", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
