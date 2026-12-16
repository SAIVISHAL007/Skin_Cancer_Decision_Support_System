"""
Honest, blind evaluation of user's real-world test folder:
C:\\Users\\DELL\\OneDrive\\Documents\\SkinCancer_Testing_RealWorldImages
- Deliberately ignores all filenames (passes neutral metadata only).
- Uses the exact same 384x384 transforms & 4-view TTA used in Streamlit.
- Reports exact Correct (Top-1) / Near (Top-2/3) / Wrong (outside Top-3).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.convnext384_model import ConvNeXt384MultimodalModel
from src.data.ham10000_dataset import LOCALIZATION_CAT, SEX_CAT
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES
from src.data.transforms import get_val_transforms

TEST_ROOT = Path(r"C:\Users\DELL\OneDrive\Documents\SkinCancer_Testing_RealWorldImages")
FOLDER_TO_DX = {
    "AK": "ak",
    "BCC": "bcc",
    "MCC": "mcc",
    "Melnoma": "mel",
    "Melanoma": "mel",
    "SCC": "scc",
}


def make_neutral_meta(device: torch.device) -> torch.Tensor:
    age = np.array([[0.55]], dtype=np.float32)
    sex_oh = np.zeros((1, len(SEX_CAT)), dtype=np.float32)
    sex_oh[0, SEX_CAT.index("unknown")] = 1.0
    loc_oh = np.zeros((1, len(LOCALIZATION_CAT)), dtype=np.float32)
    loc_oh[0, LOCALIZATION_CAT.index("unknown")] = 1.0
    return torch.tensor(np.hstack([age, sex_oh, loc_oh]), dtype=torch.float32, device=device)


def load_model(ckpt_path: Path, device: torch.device) -> ConvNeXt384MultimodalModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = ConvNeXt384MultimodalModel(num_classes=len(MULTIDOMAIN_CLASSES), pretrained=False).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m


def score_probs(rows: List[Dict], probs_list: List[np.ndarray], label: str) -> None:
    print(f"\n=== {label} ===")
    tot_ok = tot_near = tot_wrong = tot_n = 0
    for dx in ["ak", "bcc", "mel", "scc", "mcc"]:
        idxs = [i for i, r in enumerate(rows) if r["true_dx"] == dx]
        if not idxs:
            continue
        ok = near = wrong = 0
        for i in idxs:
            p = probs_list[i]
            top3 = [MULTIDOMAIN_CLASSES[j] for j in np.argsort(-p)[:3]]
            if top3[0] == dx:
                ok += 1
            elif dx in top3[1:3]:
                near += 1
            else:
                wrong += 1
        print(f"  {dx.upper():4s} ({len(idxs):2d}): Correct={ok:2d} | Near={near:2d} | Wrong={wrong:2d} | Top-3={ok+near:2d}/{len(idxs)}")
        if dx != "mcc":
            tot_ok += ok
            tot_near += near
            tot_wrong += wrong
            tot_n += len(idxs)
    print(
        f"  TRAINED-4 TOTAL ({tot_n}): Correct={tot_ok} ({tot_ok/tot_n*100:.1f}%) | "
        f"Near={tot_near} | Wrong={tot_wrong} | Top-3={tot_ok+tot_near}/{tot_n} ({(tot_ok+tot_near)/tot_n*100:.1f}%)"
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    meta = make_neutral_meta(device)
    if "--streamlit-default" in sys.argv:
        age = np.array([[0.62]], dtype=np.float32)
        sex_oh = np.zeros((1, len(SEX_CAT)), dtype=np.float32)
        sex_oh[0, SEX_CAT.index("male")] = 1.0
        loc_oh = np.zeros((1, len(LOCALIZATION_CAT)), dtype=np.float32)
        loc_oh[0, LOCALIZATION_CAT.index("face")] = 1.0
        meta = torch.tensor(np.hstack([age, sex_oh, loc_oh]), dtype=torch.float32, device=device)

    m22 = load_model(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v3.pt", device)
    m23 = load_model(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v23.pt", device)

    rows: List[Dict] = []
    p22_list: List[np.ndarray] = []
    p23_list: List[np.ndarray] = []

    for folder in sorted(TEST_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        dx = FOLDER_TO_DX.get(folder.name)
        if dx is None:
            continue
        imgs = sorted([f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
        for f in imgs:
            rgb = np.array(Image.open(f).convert("RGB"))
            x = tfm(image=rgb)["image"].unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p22 = m22.predict_tta(x, meta)["probs"][0].cpu().numpy()
                p23 = m23.predict_tta(x, meta)["probs"][0].cpu().numpy()
            rows.append({"folder": folder.name, "file": f.name, "true_dx": dx})
            p22_list.append(p22)
            p23_list.append(p23)

    print(f"Evaluated {len(rows)} blind real-world images (neutral metadata, filenames ignored).")
    score_probs(rows, p22_list, "v2.2 alone (best_convnext384_v3.pt)")
    score_probs(rows, p23_list, "v2.3 alone (best_convnext384_v23.pt)")
    score_probs(rows, [0.35 * a + 0.65 * b for a, b in zip(p22_list, p23_list)], "Ensemble (0.35 v2.2 + 0.65 v2.3) [CURRENT LIVE]")
    score_probs(rows, [0.50 * a + 0.50 * b for a, b in zip(p22_list, p23_list)], "Ensemble (0.50 v2.2 + 0.50 v2.3)")
    score_probs(rows, [0.65 * a + 0.35 * b for a, b in zip(p22_list, p23_list)], "Ensemble (0.65 v2.2 + 0.35 v2.3)")

    # Print per-image SCC breakdown for current live ensemble
    print("\n=== PER-IMAGE SCC PREDICTIONS (0.35 v2.2 + 0.65 v2.3) ===")
    for i, r in enumerate(rows):
        if r["true_dx"] != "scc":
            continue
        p = 0.35 * p22_list[i] + 0.65 * p23_list[i]
        top3 = [(MULTIDOMAIN_CLASSES[j], round(float(p[j]) * 100, 1)) for j in np.argsort(-p)[:3]]
        print(f"  {r['file']:10s} -> {top3}")


if __name__ == "__main__":
    main()
