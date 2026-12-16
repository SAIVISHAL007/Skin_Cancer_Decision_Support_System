"""
Step 2 Dataset Expansion (keeps total disk well under 15 GB, zero overlap with HAM10000/existing IDs):
Downloads curated non-overlapping images from ISIC Archive API v2 across weak & clinical classes:
- VASC (vascular lesions, angioma, hemangioma, pyogenic granuloma) — fixes 55.7% VASC!
- BCC, AK, SCC, MEL, DF, BKL — prioritizing clinical close-up/overview + diverse dermoscopy.
- Checks MCC across diagnosis fields.
Saves resized max-512px JPEGs into datasets/isic_step2/ and writes datasets/isic_step2/isic_step2_metadata.csv.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "datasets" / "isic_step2"
USER_AGENT = "SkinCancerCDSSResearch/2.0"

TARGETS = [
    ("vasc", 'diagnosis_3:"Vascular lesion"', 500),
    ("vasc", 'diagnosis_2:"Vascular lesion"', 300),
    ("bcc", 'diagnosis_3:"Basal cell carcinoma" AND image_type:"clinical:close-up"', 400),
    ("bcc", 'diagnosis_3:"Basal cell carcinoma"', 800),
    ("ak", 'diagnosis_3:"Solar or actinic keratosis" AND image_type:"clinical:close-up"', 300),
    ("ak", 'diagnosis_3:"Solar or actinic keratosis"', 600),
    ("scc", 'diagnosis_3:"Squamous cell carcinoma, invasive" AND image_type:"clinical:close-up"', 300),
    ("scc", 'diagnosis_3:"Squamous cell carcinoma in situ"', 500),
    ("mel", 'diagnosis_2:"Malignant melanocytic proliferations (Melanoma)" AND image_type:"clinical:close-up"', 400),
    ("mel", 'diagnosis_3:"Melanoma, NOS"', 600),
    ("df", 'diagnosis_3:"Dermatofibroma"', 400),
    ("bkl", 'diagnosis_3:"Seborrheic keratosis"', 600),
    ("mcc", 'diagnosis_3:"Merkel cell carcinoma"', 200),
]

SITE_MAP = {
    "head/neck": "face",
    "anterior torso": "chest",
    "posterior torso": "back",
    "upper extremity": "upper extremity",
    "lower extremity": "lower extremity",
    "palms/soles": "hand",
    "oral/genital": "genital",
    "trunk": "trunk",
}


def api_get_json(url: str) -> Dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_existing_ids() -> Set[str]:
    ids: Set[str] = set()
    ham_p = PROJECT_ROOT / "datasets/ham10000/HAM10000_metadata.csv"
    if ham_p.exists():
        ids.update(pd.read_csv(ham_p)["image_id"].astype(str).tolist())
    rare_p = PROJECT_ROOT / "datasets/isic_rare/isic_rare_metadata.csv"
    if rare_p.exists():
        ids.update(pd.read_csv(rare_p)["isic_id"].astype(str).tolist())
    man_p = PROJECT_ROOT / "experiments/configs/v23_clinical_scc_manifest.csv"
    if man_p.exists():
        df_m = pd.read_csv(man_p)
        for p in df_m["image_path"].astype(str):
            stem = Path(p).stem
            if stem.startswith("ISIC_"):
                ids.add(stem)
    return ids


def fetch_candidates(dx: str, query: str, limit: int, existing_ids: Set[str]) -> List[Dict]:
    items: List[Dict] = []
    enc = urllib.parse.quote(query)
    url = f"https://api.isic-archive.com/api/v2/images/search/?limit=100&query={enc}"
    pages = 0
    try:
        while url and len(items) < limit and pages < 12:
            data = api_get_json(url)
            results = data.get("results", [])
            if not results:
                break
            if pages == 0:
                print(f"[{dx.upper()}] query='{query}' total_available={data.get('count', len(results))}")
            for r in results:
                isic_id = str(r.get("isic_id", "")).strip()
                if not isic_id or isic_id in existing_ids:
                    continue
                img_url = (r.get("files") or {}).get("full", {}).get("url")
                if not img_url:
                    continue
                existing_ids.add(isic_id)
                clin = (r.get("metadata") or {}).get("clinical") or {}
                acq = (r.get("metadata") or {}).get("acquisition") or {}
                img_type = str(acq.get("image_type") or "").lower()
                modality = "clinical" if "clinical" in img_type else "dermoscopy"
                site_raw = str(clin.get("anatom_site_1") or "").strip().lower()
                sex_raw = str(clin.get("sex") or "").strip().lower()
                age_raw = clin.get("age_approx")
                items.append(
                    {
                        "isic_id": isic_id,
                        "dx": dx,
                        "orig_dx": str(clin.get("diagnosis_3") or clin.get("diagnosis_2") or dx),
                        "modality": modality,
                        "img_url": img_url,
                        "age": float(age_raw) if age_raw is not None else 45.0,
                        "sex": sex_raw if sex_raw in {"male", "female"} else "unknown",
                        "localization": SITE_MAP.get(site_raw, "unknown"),
                        "patient_id": str(clin.get("patient_id") or clin.get("lesion_id") or isic_id),
                    }
                )
                if len(items) >= limit:
                    break
            url = data.get("next")
            pages += 1
    except Exception as e:
        print(f"[{dx.upper()}] query warning '{query}': {e}")
    return items


def download_one(item: Dict) -> Dict | None:
    cls_dir = OUT_DIR / item["dx"]
    cls_dir.mkdir(parents=True, exist_ok=True)
    out_path = cls_dir / f"{item['isic_id']}.jpg"
    if not out_path.exists():
        try:
            req = urllib.request.Request(item["img_url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = im.size
            if max(w, h) > 512:
                scale = 512.0 / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
            im.save(out_path, format="JPEG", quality=92)
        except Exception:
            return None
    item_out = dict(item)
    item_out["rel_path"] = f"datasets/isic_step2/{item['dx']}/{item['isic_id']}.jpg"
    return item_out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_ids = load_existing_ids()
    print(f"Loaded {len(existing_ids)} existing ISIC/HAM IDs to strictly skip.")

    all_candidates: List[Dict] = []
    for dx, query, limit in TARGETS:
        cands = fetch_candidates(dx, query, limit, existing_ids)
        print(f"  -> Queued {len(cands)} new {dx.upper()} candidates")
        all_candidates.extend(cands)

    print(f"Downloading {len(all_candidates)} images with 16 workers...")
    t0 = time.time()
    saved: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(download_one, all_candidates):
            if res is not None:
                saved.append(res)
                if len(saved) % 250 == 0:
                    print(f"  Downloaded {len(saved)}/{len(all_candidates)} ({time.time()-t0:.1f}s)")

    df_out = pd.DataFrame(saved)
    meta_path = OUT_DIR / "isic_step2_metadata.csv"
    df_out.to_csv(meta_path, index=False)
    print(f"Done! Saved {len(df_out)} images -> {meta_path}")
    if len(df_out) > 0:
        print(df_out.groupby(["dx", "modality"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
