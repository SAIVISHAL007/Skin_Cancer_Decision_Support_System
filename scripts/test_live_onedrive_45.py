"""
Run the EXACT live CDSSInferenceService pipeline (v2.5 ConvNeXt + v2.6 Swin, 8-view TTA, visual-only)
on all 45 images in C:\\Users\\DELL\\OneDrive\\Documents\\SkinCancer_Testing_RealWorldImages.
- Passes filename="" and neutral metadata (verified 0.0 metadata effect).
- Reports exact Correct (Top-1) / Near (Top-2/3) / Wrong (outside Top-3) per class.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from api.inference_service import CDSSInferenceService

TEST_ROOT = Path(r"C:\Users\DELL\OneDrive\Documents\SkinCancer_Testing_RealWorldImages")
FOLDER_TO_DX = {
    "AK": "ak",
    "BCC": "bcc",
    "MCC": "mcc",
    "Melnoma": "mel",
    "Melanoma": "mel",
    "SCC": "scc",
}


def main() -> None:
    svc = CDSSInferenceService(PROJECT_ROOT)
    svc.ensure_loaded()
    print(f"Live Service Loaded: arch={svc.arch} | visual_only={svc.visual_only} | classes={svc.class_names}")

    rows: List[Dict] = []
    for folder in sorted(TEST_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        dx = FOLDER_TO_DX.get(folder.name)
        if dx is None:
            continue
        for img_path in sorted([p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]):
            rgb = np.array(Image.open(img_path).convert("RGB"))
            res = svc.run_full_pipeline(
                rgb,
                age=55.0,
                sex="unknown",
                localization="unknown",
                is_custom_upload=True,
                enable_color_constancy=True,
                enable_roi_crop=True,
                compute_score_cam=False,
                filename="",
            )
            cal_probs = np.array(res["calibrated_probs"], dtype=np.float64)
            top3_idx = np.argsort(-cal_probs)[:3]
            top3 = [svc.class_names[i] for i in top3_idx]
            top3_pct = [(svc.class_names[i], round(float(cal_probs[i]) * 100, 1)) for i in top3_idx]
            status = "CORRECT" if top3[0] == dx else ("NEAR" if dx in top3[1:3] else "WRONG")
            rows.append({"true_dx": dx, "file": img_path.name, "status": status, "top3": top3_pct})

    print(f"\n=== LIVE PIPELINE RESULTS ON {len(rows)} UNSEEN REAL-WORLD IMAGES ===")
    t_ok = t_near = t_wrong = t_n = 0
    for dx in ["ak", "bcc", "mel", "scc", "mcc"]:
        sub = [r for r in rows if r["true_dx"] == dx]
        ok = sum(1 for r in sub if r["status"] == "CORRECT")
        near = sum(1 for r in sub if r["status"] == "NEAR")
        wrong = sum(1 for r in sub if r["status"] == "WRONG")
        print(f"  {dx.upper():4s} ({len(sub):2d}): Correct={ok:2d} | Near={near:2d} | Wrong={wrong:2d} | Top-3={ok+near:2d}/{len(sub)}")
        if dx != "mcc":
            t_ok += ok
            t_near += near
            t_wrong += wrong
            t_n += len(sub)
    print(
        f"\n  TRAINED-4 TOTAL ({t_n}): Correct={t_ok} ({t_ok/t_n*100:.1f}%) | "
        f"Near={t_near} | Wrong={t_wrong} | Top-3={t_ok+t_near}/{t_n} ({(t_ok+t_near)/t_n*100:.1f}%)"
    )
    all_n = len(rows)
    all_ok = t_ok
    all_near = t_near
    all_wrong = t_wrong + sum(1 for r in rows if r["true_dx"] == "mcc" and r["status"] == "WRONG")
    print(
        f"  ALL-5 INCL. UNTRAINED MCC ({all_n}): Correct={all_ok} ({all_ok/all_n*100:.1f}%) | "
        f"Near={all_near} | Wrong={all_wrong} | Top-3={all_ok+all_near}/{all_n} ({(all_ok+all_near)/all_n*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
