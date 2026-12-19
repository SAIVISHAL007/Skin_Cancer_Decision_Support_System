"""
Side-by-side blind test on C:\\Users\\DELL\\OneDrive\\Documents\\SkinCancer_Testing_RealWorldImages (45 images):
1. 9-Class Visual Ensemble: 0.50 v2.5 (ConvNeXt) + 0.50 v2.6 (Swin)
2. 7-Class HAM10000 Specialist Ensemble: 0.50 v2.7 M1 (ConvNeXt HAM7) + 0.50 v2.7 M2 (Swin HAM7)
Zero metadata, 8-view TTA, filenames ignored.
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

HAM7_CLASSES = ["ak", "bcc", "bkl", "df", "mel", "nv", "vasc"]
TEST_ROOT = Path(r"C:\Users\DELL\OneDrive\Documents\SkinCancer_Testing_RealWorldImages")
FOLDER_TO_DX = {"AK": "ak", "BCC": "bcc", "MCC": "mcc", "Melnoma": "mel", "Melanoma": "mel", "SCC": "scc"}


def load_m(ckpt_path: Path, n_cls: int, device: torch.device) -> ConvNeXt384MultimodalModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bname = str(ckpt.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384"))
    m = ConvNeXt384MultimodalModel(num_classes=n_cls, pretrained=False, backbone_name=bname).to(device)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    return m


def score(rows: List[Dict], probs_list: List[np.ndarray], cls_names: List[str], label: str, trained_dxs: List[str]) -> None:
    print(f"\n=== {label} ===")
    t_ok = t_near = t_wrong = t_n = 0
    for dx in ["ak", "bcc", "mel", "scc", "mcc"]:
        idxs = [i for i, r in enumerate(rows) if r["true_dx"] == dx]
        ok = near = wrong = 0
        for i in idxs:
            top3 = [cls_names[j] for j in np.argsort(-probs_list[i])[:3]]
            if top3[0] == dx:
                ok += 1
            elif dx in top3[1:3]:
                near += 1
            else:
                wrong += 1
        note = " (not in 7c)" if dx not in trained_dxs else ""
        print(f"  {dx.upper():4s} ({len(idxs):2d}): Correct={ok:2d} | Near={near:2d} | Wrong={wrong:2d} | Top-3={ok+near:2d}/{len(idxs)}{note}")
        if dx in trained_dxs:
            t_ok += ok
            t_near += near
            t_wrong += wrong
            t_n += len(idxs)
    print(
        f"  TRAINED-CLASSES TOTAL ({t_n}): Correct={t_ok} ({t_ok/t_n*100:.1f}%) | "
        f"Near={t_near} | Wrong={t_wrong} | Top-3={t_ok+t_near}/{t_n} ({(t_ok+t_near)/t_n*100:.1f}%)"
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_val_transforms(img_size=(384, 384))
    meta0 = torch.zeros((1, 1 + len(SEX_CAT) + len(LOCALIZATION_CAT)), dtype=torch.float32, device=device)

    m_c9 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_v25_visual.pt", 9, device)
    m_s9 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_v26_visual.pt", 9, device)
    m_c7 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_convnext384_ham7_v27.pt", 7, device)
    m_s7 = load_m(PROJECT_ROOT / "experiments/checkpoints/best_swin384_ham7_v27.pt", 7, device)

    rows: List[Dict] = []
    p9_list, p7_list = [], []
    for folder in sorted(TEST_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        dx = FOLDER_TO_DX.get(folder.name)
        if dx is None:
            continue
        for f in sorted([p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]):
            rgb = np.array(Image.open(f).convert("RGB"))
            x = tfm(image=rgb)["image"].unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p9 = 0.5 * m_c9.predict_tta(x, meta0)["probs"][0].cpu().numpy() + 0.5 * m_s9.predict_tta(x, meta0)["probs"][0].cpu().numpy()
                p7 = 0.5 * m_c7.predict_tta(x, meta0)["probs"][0].cpu().numpy() + 0.5 * m_s7.predict_tta(x, meta0)["probs"][0].cpu().numpy()
            rows.append({"true_dx": dx})
            p9_list.append(p9)
            p7_list.append(p7)

    score(rows, p9_list, list(MULTIDOMAIN_CLASSES), "9-Class Ensemble (v2.5 + v2.6)", ["ak", "bcc", "mel", "scc"])
    score(rows, p7_list, HAM7_CLASSES, "7-Class HAM10000 Specialist (v2.7)", ["ak", "bcc", "mel"])


if __name__ == "__main__":
    main()
