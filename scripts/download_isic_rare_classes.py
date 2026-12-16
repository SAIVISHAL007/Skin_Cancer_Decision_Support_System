"""
Download curated, non-overlapping rare-class dermatology images from ISIC Archive API v2:
- SCC (Squamous cell carcinoma)
- DF (Dermatofibroma)
- VASC (Vascular lesion)
- MCC (Merkel cell carcinoma) — if available in ISIC v2
- AK (Actinic keratosis)

Deduplicates strictly against HAM10000 and existing manifest IDs.
Resizes saved JPEGs to max 512px longest edge (preserves crisp 384x384 crops while keeping disk tiny).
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
OUT_DIR = PROJECT_ROOT / "datasets" / "isic_rare"
USER_AGENT = "SkinCancerCDSSResearch/1.0"

TARGETS = [
    ("scc", 'diagnosis_3:"Squamous cell carcinoma, invasive" OR diagnosis_3:"Squamous cell carcinoma in situ"', 600),
    ("df", 'diagnosis_3:"Dermatofibroma"', 400),
    ("vasc", 'diagnosis_3:"Vascular lesion" OR diagnosis_3:"Angioma"', 350),
    ("mcc", 'diagnosis_3:"Merkel cell carcinoma" OR diagnosis_4:"Merkel cell carcinoma"', 350),
    ("ak", 'diagnosis_3:"Actinic keratosis" OR diagnosis_3:"Solar or actinic keratosis"', 300),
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


def fetch_candidates(dx: str, query: str, limit: int, existing_ids: Set[str]) -> List[Dict]:
    items: List[Dict] = []
    # Fallback simpler queries if OR returns 0
    queries = [query]
    if " OR " in query:
        queries.extend([q.strip() for q in query.split(" OR ")])

    for q in queries:
        if len(items) >= limit:
            break
        enc = urllib.parse.quote(q)
        url = f"https://api.isic-archive.com/api/v2/images/search/?limit=100&query={enc}"
        pages = 0
        try:
            while url and len(items) < limit and pages < 12:
                data = api_get_json(url)
                results = data.get("results", [])
                if not results:
                    break
                if pages == 0:
                    print(f"[{dx.upper()}] query='{q}' total_available={data.get('count', len(results))}")
                for r in results:
                    isic_id = str(r.get("isic_id", "")).strip()
                    if not isic_id or isic_id in existing_ids:
                        continue
                    img_url = (r.get("files") or {}).get("full", {}).get("url")
                    if not img_url:
                        continue
                    existing_ids.add(isic_id)
                    clin = (r.get("metadata") or {}).get("clinical") or {}
                    site_raw = str(clin.get("anatom_site_1") or "").strip().lower()
                    sex_raw = str(clin.get("sex") or "").strip().lower()
                    age_raw = clin.get("age_approx")
                    items.append(
                        {
                            "isic_id": isic_id,
                            "dx": dx,
                            "orig_dx": str(clin.get("diagnosis_3") or clin.get("diagnosis_4") or dx),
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
            print(f"[{dx.upper()}] query warning '{q}': {e}")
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
            if max(im.size) > 512:
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            im.save(out_path, format="JPEG", quality=92)
        except Exception:
            return None
    rec = dict(item)
    rec.pop("img_url", None)
    rec["image_path"] = out_path.relative_to(PROJECT_ROOT).as_posix()
    return rec


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing IDs to strictly avoid any overlap with HAM10000 / ISIC-9 / etc.
    existing_ids: Set[str] = set()
    manifest_p = PROJECT_ROOT / "experiments/configs/multidomain_manifest.csv"
    if manifest_p.exists():
        mdf = pd.read_csv(manifest_p, usecols=["source_image_id"])
        existing_ids.update(mdf["source_image_id"].astype(str).tolist())
    ham_p = PROJECT_ROOT / "datasets/ham10000/HAM10000_metadata.csv"
    if ham_p.exists():
        hdf = pd.read_csv(ham_p, usecols=["image_id"])
        existing_ids.update(hdf["image_id"].astype(str).tolist())

    all_rows: List[Dict] = []
    for dx, query, cap in TARGETS:
        cands = fetch_candidates(dx, query, cap, existing_ids)
        print(f"[{dx.upper()}] Downloading {len(cands)} unique images...")
        saved = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for rec in ex.map(download_one, cands):
                if rec is not None:
                    all_rows.append(rec)
                    saved += 1
        print(f"[{dx.upper()}] Saved {saved}/{len(cands)} images.")

    out_df = pd.DataFrame(all_rows)
    meta_path = OUT_DIR / "isic_rare_metadata.csv"
    out_df.to_csv(meta_path, index=False)
    print(f"\nDone in {time.time()-t0:.1f}s! Total saved: {len(out_df)} -> {meta_path}")
    if len(out_df) > 0:
        print(out_df["dx"].value_counts().to_string())


if __name__ == "__main__":
    main()
