"""Smoke test: verify live CDSSInferenceService loads v2.4 visual-only and is 100% metadata-invariant."""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from api.inference_service import CDSSInferenceService


def main() -> None:
    svc = CDSSInferenceService(PROJECT_ROOT)
    svc.ensure_loaded()
    print(f"arch={svc.arch} | visual_only={svc.visual_only} | num_classes={len(svc.class_names)}")
    rng = np.random.default_rng(42)
    dummy = rng.integers(0, 255, size=(384, 384, 3), dtype=np.uint8)
    r_unk = svc.run_full_pipeline(dummy, age=55.0, sex="unknown", localization="unknown", is_custom_upload=False)
    r_face = svc.run_full_pipeline(dummy, age=62.0, sex="male", localization="face", is_custom_upload=False)
    p_unk = np.array(r_unk["raw_probs"], dtype=np.float64)
    p_face = np.array(r_face["raw_probs"], dtype=np.float64)
    diff = float(np.max(np.abs(p_unk - p_face)))
    print(f"max_abs_prob_diff(55/unk/unk vs 62/male/face) = {diff:.10f}")
    assert svc.visual_only is True, "Expected v2.4 visual_only=True"
    assert diff == 0.0, f"Expected 0.0 diff, got {diff}"
    print("PASS: Live inference service is 100% metadata-invariant!")


if __name__ == "__main__":
    main()
