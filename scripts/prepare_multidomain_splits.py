"""
Build a zero-leakage unified multi-domain manifest and train/val split across:
1. HAM10000 (dermoscopic, Fold-0 preserved from fold_assignments.json)
2. PAD-UFES-20 (clinical smartphone photos, grouped by patient_id)
3. ISIC 9-Class (dermoscopic, deduplicated against HAM10000)
4. Derm7pt (paired clinical + dermoscopic photos, grouped by case_num)
5. Fitzpatrick17k (diverse skin tones clinical photos + inflammatory rash negatives)

Output:
- experiments/configs/multidomain_manifest.csv
- experiments/configs/multidomain_splits.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MULTIDOMAIN_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc", "scc", "rash"]

PAD_REGION_MAP = {
    "FACE": "face",
    "NOSE": "face",
    "LIP": "face",
    "FOREARM": "upper extremity",
    "ARM": "upper extremity",
    "THIGH": "lower extremity",
    "CHEST": "chest",
    "BACK": "back",
    "HAND": "hand",
    "NECK": "neck",
    "EAR": "ear",
    "ABDOMEN": "abdomen",
    "SCALP": "scalp",
    "FOOT": "foot",
}

PAD_DX_MAP = {
    "ACK": "ak",
    "BCC": "bcc",
    "MEL": "mel",
    "NEV": "nv",
    "SCC": "scc",
    "SEK": "bkl",
}

ISIC9_FOLDER_MAP = {
    "actinic keratosis": "ak",
    "basal cell carcinoma": "bcc",
    "dermatofibroma": "df",
    "melanoma": "mel",
    "nevus": "nv",
    "pigmented benign keratosis": "bkl",
    "seborrheic keratosis": "bkl",
    "squamous cell carcinoma": "scc",
    "vascular lesion": "vasc",
}

DERM7PT_LOC_MAP = {
    "back": "back",
    "lower limbs": "lower extremity",
    "upper limbs": "upper extremity",
    "abdomen": "abdomen",
    "chest": "chest",
    "head neck": "neck",
    "acral": "hand",
    "buttocks": "trunk",
    "genital areas": "genital",
}

FITZ_LESION_MAP = {
    "actinic keratosis": "ak",
    "squamous cell carcinoma": "scc",
    "basal cell carcinoma": "bcc",
    "solid cystic basal cell carcinoma": "bcc",
    "basal cell carcinoma morpheiform": "bcc",
    "melanoma": "mel",
    "superficial spreading melanoma ssm": "mel",
    "malignant melanoma": "mel",
    "lentigo maligna": "mel",
    "seborrheic keratosis": "bkl",
    "dermatofibroma": "df",
    "nevocytic nevus": "nv",
    "halo nevus": "nv",
    "congenital nevus": "nv",
    "becker nevus": "nv",
    "epidermal nevus": "nv",
    "telangiectases": "vasc",
    "pyogenic granuloma": "vasc",
    "granuloma pyogenic": "vasc",
    "port wine stain": "vasc",
}


def _map_derm7pt_dx(dx: str) -> Optional[str]:
    d = dx.strip().lower()
    if d == "basal cell carcinoma":
        return "bcc"
    if d in {"seborrheic keratosis", "lentigo"}:
        return "bkl"
    if d == "dermatofibroma":
        return "df"
    if d.startswith("melanoma"):
        return "mel"
    if "nevus" in d:
        return "nv"
    if d == "vascular lesion":
        return "vasc"
    return None


def _rel_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def collect_ham10000() -> Tuple[List[Dict], Set[str]]:
    ham_dir = PROJECT_ROOT / "datasets" / "ham10000"
    meta_df = pd.read_csv(ham_dir / "HAM10000_metadata.csv")
    with open(PROJECT_ROOT / "experiments" / "configs" / "fold_assignments.json", "r", encoding="utf-8") as f:
        fold0 = json.load(f)["fold_0"]

    train_ids = set(fold0["train"])
    val_ids = set(fold0["val"])

    img_lookup: Dict[str, Path] = {}
    for sub in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        d = ham_dir / sub
        if d.exists():
            for p in d.glob("*.jpg"):
                img_lookup[p.stem] = p

    rows: List[Dict] = []
    seen_ids: Set[str] = set()
    for _, r in meta_df.iterrows():
        img_id = str(r["image_id"])
        seen_ids.add(img_id)
        img_path = img_lookup.get(img_id)
        if img_path is None:
            continue
        if img_id in train_ids:
            split = "train"
        elif img_id in val_ids:
            split = "val"
        else:
            continue
        orig_dx = str(r["dx"]).strip().lower()
        dx = "ak" if orig_dx == "akiec" else orig_dx
        rows.append(
            {
                "image_id": f"ham_{img_id}",
                "source_image_id": img_id,
                "group_id": f"ham_{r['lesion_id']}",
                "dataset": "ham10000",
                "modality": "dermoscopic",
                "dx": dx,
                "orig_dx": orig_dx,
                "age": float(r["age"]) if pd.notna(r["age"]) else 45.0,
                "sex": str(r["sex"]).strip().lower() if pd.notna(r["sex"]) else "unknown",
                "localization": str(r["localization"]).strip().lower() if pd.notna(r["localization"]) else "unknown",
                "image_path": _rel_path(img_path),
                "split": split,
            }
        )
    return rows, seen_ids


def collect_pad_ufes_20() -> List[Dict]:
    pad_dir = PROJECT_ROOT / "datasets" / "pad_ufes_20"
    df = pd.read_csv(pad_dir / "metadata.csv")

    img_lookup: Dict[str, Path] = {}
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in pad_dir.rglob(ext):
            img_lookup[p.name] = p
            img_lookup[p.stem] = p

    valid_rows: List[Dict] = []
    for _, r in df.iterrows():
        orig_dx = str(r["diagnostic"]).strip().upper()
        dx = PAD_DX_MAP.get(orig_dx)
        if dx is None:
            continue
        img_name = str(r["img_id"]).strip()
        img_path = img_lookup.get(img_name) or img_lookup.get(Path(img_name).stem)
        if img_path is None:
            continue
        gender = str(r["gender"]).strip().upper() if pd.notna(r["gender"]) else "UNKNOWN"
        sex = "male" if gender == "MALE" else ("female" if gender == "FEMALE" else "unknown")
        region = str(r["region"]).strip().upper() if pd.notna(r["region"]) else ""
        loc = PAD_REGION_MAP.get(region, "unknown")
        patient = str(r["patient_id"]).strip() if pd.notna(r["patient_id"]) else str(r["lesion_id"])
        valid_rows.append(
            {
                "image_id": f"pad_{Path(img_name).stem}",
                "source_image_id": Path(img_name).stem,
                "group_id": f"pad_{patient}",
                "dataset": "pad_ufes_20",
                "modality": "clinical",
                "dx": dx,
                "orig_dx": orig_dx,
                "age": float(r["age"]) if pd.notna(r["age"]) else 45.0,
                "sex": sex,
                "localization": loc,
                "image_path": _rel_path(img_path),
            }
        )

    if not valid_rows:
        return []

    sub_df = pd.DataFrame(valid_rows)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _, val_idx = next(sgkf.split(sub_df, sub_df["dx"], sub_df["group_id"]))
    val_set = set(val_idx.tolist())
    for i, row in enumerate(valid_rows):
        row["split"] = "val" if i in val_set else "train"
    return valid_rows


def collect_isic_9class(ham_ids: Set[str]) -> List[Dict]:
    base = (
        PROJECT_ROOT
        / "datasets"
        / "isic_9class"
        / "Skin cancer ISIC The International Skin Imaging Collaboration"
    )
    rows: List[Dict] = []
    seen_stems: Set[str] = set()
    for split_folder, split_name in (("Train", "train"), ("Test", "val")):
        split_dir = base / split_folder
        if not split_dir.exists():
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            dx = ISIC9_FOLDER_MAP.get(class_dir.name.strip().lower())
            if dx is None:
                continue
            for p in sorted(class_dir.glob("*.jpg")):
                stem = p.stem
                if stem in ham_ids or stem in seen_stems:
                    continue
                seen_stems.add(stem)
                rows.append(
                    {
                        "image_id": f"isic9_{stem}",
                        "source_image_id": stem,
                        "group_id": f"isic9_{stem}",
                        "dataset": "isic_9class",
                        "modality": "dermoscopic",
                        "dx": dx,
                        "orig_dx": class_dir.name,
                        "age": 45.0,
                        "sex": "unknown",
                        "localization": "unknown",
                        "image_path": _rel_path(p),
                        "split": split_name,
                    }
                )
    return rows


def collect_derm7pt() -> List[Dict]:
    base = PROJECT_ROOT / "datasets" / "derm7pt" / "release_v0"
    meta_df = pd.read_csv(base / "meta" / "meta.csv")
    train_idx = set(pd.read_csv(base / "meta" / "train_indexes.csv")["indexes"].astype(int).tolist())
    valid_idx = set(pd.read_csv(base / "meta" / "valid_indexes.csv")["indexes"].astype(int).tolist())
    test_idx = set(pd.read_csv(base / "meta" / "test_indexes.csv")["indexes"].astype(int).tolist())

    img_root = base / "images"
    rows: List[Dict] = []
    for idx, r in meta_df.iterrows():
        dx = _map_derm7pt_dx(r["diagnosis"])
        if dx is None:
            continue
        if idx in train_idx:
            split = "train"
        elif idx in valid_idx or idx in test_idx:
            split = "val"
        else:
            continue

        sex = str(r["sex"]).strip().lower() if pd.notna(r["sex"]) else "unknown"
        if sex not in {"male", "female"}:
            sex = "unknown"
        loc = DERM7PT_LOC_MAP.get(str(r["location"]).strip().lower(), "unknown")
        case_num = str(r["case_num"])

        for col, mod in (("clinic", "clinical"), ("derm", "dermoscopic")):
            rel = r.get(col)
            if pd.isna(rel):
                continue
            p = img_root / str(rel).strip()
            if not p.exists():
                continue
            rows.append(
                {
                    "image_id": f"d7_{case_num}_{col}",
                    "source_image_id": f"d7_{case_num}_{col}",
                    "group_id": f"d7_case_{case_num}",
                    "dataset": "derm7pt",
                    "modality": mod,
                    "dx": dx,
                    "orig_dx": str(r["diagnosis"]),
                    "age": 45.0,
                    "sex": sex,
                    "localization": loc,
                    "image_path": _rel_path(p),
                    "split": split,
                }
            )
    return rows


def collect_fitzpatrick17k(max_rash: int = 2500) -> List[Dict]:
    base = PROJECT_ROOT / "datasets" / "fitzpatrick17k" / "New folder"
    df = pd.read_csv(base / "fitzpatrick17k (1).csv")
    img_dir = base / "background removed"
    existing = {p.stem: p for p in img_dir.glob("*.jpg")}

    lesion_rows: List[Dict] = []
    rash_candidates: List[Dict] = []

    for _, r in df.iterrows():
        h = str(r["md5hash"]).strip()
        img_path = existing.get(h)
        if img_path is None:
            continue
        lbl = str(r["label"]).strip().lower()
        nine = str(r["nine_partition_label"]).strip().lower()

        dx = FITZ_LESION_MAP.get(lbl)
        if dx is not None:
            lesion_rows.append(
                {
                    "image_id": f"fitz_{h}",
                    "source_image_id": h,
                    "group_id": f"fitz_{h}",
                    "dataset": "fitzpatrick17k",
                    "modality": "clinical",
                    "dx": dx,
                    "orig_dx": lbl,
                    "age": 45.0,
                    "sex": "unknown",
                    "localization": "unknown",
                    "image_path": _rel_path(img_path),
                    "strat_key": f"{dx}_{r['fitzpatrick_scale']}",
                }
            )
        elif nine == "inflammatory":
            rash_candidates.append(
                {
                    "image_id": f"fitz_{h}",
                    "source_image_id": h,
                    "group_id": f"fitz_{h}",
                    "dataset": "fitzpatrick17k",
                    "modality": "clinical",
                    "dx": "rash",
                    "orig_dx": lbl,
                    "age": 45.0,
                    "sex": "unknown",
                    "localization": "unknown",
                    "image_path": _rel_path(img_path),
                    "strat_key": f"rash_{r['fitzpatrick_scale']}",
                }
            )

    # Stratified subsample of inflammatory rash negatives across Fitzpatrick skin tones
    if len(rash_candidates) > max_rash:
        rash_df = pd.DataFrame(rash_candidates)
        sss_cap = StratifiedShuffleSplit(n_splits=1, train_size=max_rash, random_state=42)
        keep_idx, _ = next(sss_cap.split(rash_df, rash_df["strat_key"]))
        rash_rows = [rash_candidates[i] for i in keep_idx]
    else:
        rash_rows = rash_candidates

    all_fitz = lesion_rows + rash_rows
    fitz_df = pd.DataFrame(all_fitz)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, val_idx = next(sss.split(fitz_df, fitz_df["dx"]))
    val_set = set(val_idx.tolist())
    for i, row in enumerate(all_fitz):
        row["split"] = "val" if i in val_set else "train"
        row.pop("strat_key", None)
    return all_fitz


def main() -> None:
    ham_rows, ham_ids = collect_ham10000()
    pad_rows = collect_pad_ufes_20()
    isic9_rows = collect_isic_9class(ham_ids)
    derm7pt_rows = collect_derm7pt()
    fitz_rows = collect_fitzpatrick17k(max_rash=2500)

    all_rows = ham_rows + pad_rows + isic9_rows + derm7pt_rows + fitz_rows
    manifest = pd.DataFrame(all_rows)

    # Strict zero-leakage assertions
    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"]

    id_overlap = set(train_df["source_image_id"]) & set(val_df["source_image_id"])
    grp_overlap = set(train_df["group_id"]) & set(val_df["group_id"])
    assert len(id_overlap) == 0, f"Image ID leakage detected: {len(id_overlap)}"
    assert len(grp_overlap) == 0, f"Group ID leakage detected: {len(grp_overlap)}"
    assert set(manifest["dx"].unique()).issubset(set(MULTIDOMAIN_CLASSES))

    out_dir = PROJECT_ROOT / "experiments" / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "multidomain_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    summary = {
        "classes": MULTIDOMAIN_CLASSES,
        "total_images": len(manifest),
        "train_images": len(train_df),
        "val_images": len(val_df),
        "image_id_overlap": 0,
        "group_id_overlap": 0,
        "by_dataset": manifest.groupby(["dataset", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "by_class": manifest.groupby(["dx", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "by_modality": manifest.groupby(["modality", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
    }
    splits_path = out_dir / "multidomain_splits.json"
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved manifest: {manifest_path} ({len(manifest)} images)")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | ID overlap: 0 | Group overlap: 0")
    print("\nBy dataset:")
    print(manifest.groupby(["dataset", "split"]).size().unstack(fill_value=0))
    print("\nBy class:")
    print(manifest.groupby(["dx", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
