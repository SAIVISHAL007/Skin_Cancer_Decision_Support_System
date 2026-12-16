"""
Build v3.0 Clean Multi-Domain Manifest (HAM10000 + PAD-UFES-20 + Derm7pt + ISIC-9 + ISIC Rare + Fitzpatrick17k RASH).
Drops noisy web-scraped Fitzpatrick17k cancer labels while keeping Fitzpatrick17k inflammatory RASH negatives.
Adds deduplicated ISIC Archive rare-class images (SCC, DF, VASC, MCC, AK) grouped by patient_id/isic_id.
Strictly asserts 0 source_image_id and 0 group_id overlap between train and val.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    clean_p = PROJECT_ROOT / "experiments/configs/multidomain_clean_manifest.csv"
    base_df = pd.read_csv(clean_p)

    rare_p = PROJECT_ROOT / "datasets/isic_rare/isic_rare_metadata.csv"
    rare_rows = []
    if rare_p.exists():
        rdf = pd.read_csv(rare_p)
        existing_ids = set(base_df["source_image_id"].astype(str).tolist())
        rdf = rdf[~rdf["isic_id"].astype(str).isin(existing_ids)].copy()
        # Verify each file exists
        rdf = rdf[rdf["image_path"].apply(lambda p: (PROJECT_ROOT / str(p)).exists())].reset_index(drop=True)

        # Only include MCC if we have >= 20 real images so stratified split works cleanly
        dx_counts = rdf["dx"].value_counts()
        drop_dx = [dx for dx, cnt in dx_counts.items() if cnt < 20]
        if drop_dx:
            print(f"Skipping rare classes with <20 images: {drop_dx}")
            rdf = rdf[~rdf["dx"].isin(drop_dx)].reset_index(drop=True)

        if len(rdf) > 0:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            groups = "isicr_" + rdf["patient_id"].astype(str)
            _, val_idx = next(sgkf.split(rdf, rdf["dx"], groups))
            val_set = set(val_idx.tolist())
            for i, r in rdf.iterrows():
                rare_rows.append(
                    {
                        "image_id": f"isicr_{r['isic_id']}",
                        "source_image_id": str(r["isic_id"]),
                        "group_id": f"isicr_{r['patient_id']}",
                        "dataset": "isic_rare",
                        "modality": "dermoscopic",
                        "dx": str(r["dx"]),
                        "orig_dx": str(r["orig_dx"]),
                        "age": float(r["age"]) if pd.notna(r["age"]) else 45.0,
                        "sex": str(r["sex"]) if pd.notna(r["sex"]) else "unknown",
                        "localization": str(r["localization"]) if pd.notna(r["localization"]) else "unknown",
                        "image_path": str(r["image_path"]),
                        "split": "val" if i in val_set else "train",
                    }
                )

    if rare_rows:
        out_df = pd.concat([base_df, pd.DataFrame(rare_rows)], ignore_index=True)
    else:
        out_df = base_df.copy()

    tr = out_df[out_df["split"] == "train"]
    va = out_df[out_df["split"] == "val"]
    assert len(set(tr["source_image_id"]) & set(va["source_image_id"])) == 0, "ID leakage!"
    assert len(set(tr["group_id"]) & set(va["group_id"])) == 0, "Group leakage!"

    out_path = PROJECT_ROOT / "experiments/configs/v3_clean_manifest.csv"
    out_df.to_csv(out_path, index=False)

    summary = {
        "total_images": len(out_df),
        "train_images": len(tr),
        "val_images": len(va),
        "image_id_overlap": 0,
        "group_id_overlap": 0,
        "by_dataset": out_df.groupby(["dataset", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "by_class": out_df.groupby(["dx", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
    }
    with open(PROJECT_ROOT / "experiments/configs/v3_clean_splits.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved v3 clean manifest: {out_path} ({len(out_df)} images | Train={len(tr)} | Val={len(va)})")
    print("\nBy dataset:")
    print(out_df.groupby(["dataset", "split"]).size().unstack(fill_value=0))
    print("\nBy class:")
    print(out_df.groupby(["dx", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
