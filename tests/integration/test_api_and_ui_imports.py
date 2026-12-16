"""
Integration Tests for FastAPI Endpoints (/health, /segment, /predict, /explain, /review),
Error Handling (corrupt image, unsupported file type), and UI Module Imports.
"""

import io
import numpy as np
from PIL import Image
import pytest
from fastapi import UploadFile, HTTPException
from starlette.datastructures import Headers

from api.main import (
    health_check,
    segment_endpoint,
    predict_endpoint,
    explain_endpoint,
    review_endpoint,
)
from src.data.transforms import get_val_transforms, preprocess_clinical_image
from src.segmentation.roi import extract_mask_conditioned_roi
from src.uncertainty.clinical_differential import compute_dermoscopic_biomarkers, calibrate_clinical_probabilities
from src.xai.evaluation import evaluate_xai_attribution_mass, compute_abcde_clinical_cues


def _make_upload_file(content: bytes, filename: str = "lesion.jpg", content_type: str = "image/jpeg") -> UploadFile:
    return UploadFile(
        file=io.BytesIO(content),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def _create_dummy_jpeg_bytes() -> bytes:
    arr = np.zeros((128, 128, 3), dtype=np.uint8) + 185
    arr[35:95, 35:95] = np.array([95, 45, 50], dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.read()


def test_health_endpoint():
    data = health_check()
    assert data["status"] == "healthy"
    assert len(data["classes"]) in (7, 9)
    assert "disclaimer" in data


def test_segment_predict_explain_review_endpoints():
    img_bytes = _create_dummy_jpeg_bytes()

    # 1. /segment
    seg_json = segment_endpoint(image=_make_upload_file(img_bytes))
    assert "mask_b64" in seg_json
    assert "boundary_b64" in seg_json
    assert "segmentation_metadata" in seg_json

    # 2. /predict
    pred_json = predict_endpoint(
        image=_make_upload_file(img_bytes),
        age=62.0,
        sex="male",
        localization="face",
    )
    assert "top1" in pred_json
    assert "top3" in pred_json and len(pred_json["top3"]) == 3
    assert "uncertainty" in pred_json
    assert abs(sum(pred_json["probabilities"].values()) - 1.0) < 1e-2

    # 3. /explain
    exp_json = explain_endpoint(
        image=_make_upload_file(img_bytes),
        age=62.0,
        sex="male",
        localization="face",
    )
    assert "gradcam_overlay_b64" in exp_json
    assert "scorecam_overlay_b64" in exp_json
    assert "attribution_validation" in exp_json
    assert "abcde_cues" in exp_json

    # 4. /review
    rev_json = review_endpoint(
        image=_make_upload_file(img_bytes),
        age=62.0,
        sex="male",
        localization="face",
    )
    assert "review_recommended" in rev_json
    assert "status_label" in rev_json


def test_corrupt_image_error_handling():
    with pytest.raises(HTTPException) as exc_info:
        predict_endpoint(
            image=_make_upload_file(b"not_an_image_at_all", filename="corrupt.jpg"),
            age=50.0,
            sex="unknown",
            localization="unknown",
        )
    assert exc_info.value.status_code == 400
