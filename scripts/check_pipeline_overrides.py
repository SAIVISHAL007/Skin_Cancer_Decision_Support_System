"""Quick audit: compare pure neural top-1 vs full Streamlit pipeline output on real PAD-UFES-20 val photos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from api.inference_service import CDSSInferenceService


def main() -> None:
    svc = CDSSInferenceService()
    svc.ensure_loaded()
    print("Loaded ckpt classes:", svc.class_names)

    df = pd.read_csv(PROJECT_ROOT / "experiments/configs/multidomain_manifest.csv")
    pad_val = df[(df["dataset"] == "pad_ufes_20") & (df["split"] == "val")].groupby("dx").head(8).reset_index(drop=True)

    raw_ok = disp_ok = overrides = 0
    for _, r in pad_val.iterrows():
        img = np.array(Image.open(PROJECT_ROOT / r["image_path"]).convert("RGB"))
        res = svc.run_full_pipeline(
            img,
            age=float(r["age"]),
            sex=str(r["sex"]),
            localization=str(r["localization"]),
            is_custom_upload=True,
        )
        raw_c = svc.class_names[int(np.argmax(res["raw_probs"]))]
        cands = res["clinical_analysis"]["top_candidates"]
        disp_c = cands[0][0]
        true_c = str(r["dx"])
        raw_ok += int(raw_c == true_c)
        disp_ok += int(disp_c == true_c)
        if disp_c != raw_c:
            overrides += 1
            bm = res["biomarkers"]
            print(
                f"  OVERRIDE: true={true_c:4s} raw={raw_c:4s} -> disp={disp_c:6s} "
                f"| non_les={bm['is_non_lesional']} rash={bm['is_rash']} face={bm['is_face_portrait']}"
            )
    print(f"\nPAD-UFES-20 val sample (n={len(pad_val)}): raw_ok={raw_ok}/{len(pad_val)} | disp_ok={disp_ok}/{len(pad_val)} | overrides={overrides}/{len(pad_val)}")


if __name__ == "__main__":
    main()
