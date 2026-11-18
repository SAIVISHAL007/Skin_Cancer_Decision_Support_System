"""
Unit Tests for Stage 5 (Calibration, Uncertainty, Selective Prediction)
and Stage 6 (Grad-CAM, Score-CAM, Inside-Lesion Attribution Validation, ABCDE Cues).
"""

import numpy as np
import pytest
import torch

from src.classification.model import SkinCancerCDSSModel
from src.classification.calibration import TemperatureScaler, compute_ece, compute_brier_score
from src.uncertainty.mc_dropout import MCDropoutEstimator
from src.uncertainty.abstain import ClinicalAbstainPolicy
from src.uncertainty.selective_prediction import (
    compute_pointwise_uncertainty,
    compute_top_k_capture_rate,
    compute_coverage_risk_curve,
    evaluate_specialist_review_flag,
)
from src.xai.gradcam import GradCAM, overlay_cam_and_contour
from src.xai.score_cam import ScoreCAM
from src.xai.evaluation import evaluate_xai_attribution_mass, compute_abcde_clinical_cues
from src.evaluation.metrics import evaluate_classification_predictions, CLASS_NAMES


@pytest.fixture
def dummy_model():
    return SkinCancerCDSSModel(num_classes=7, pretrained=False, enable_segmentation=True)


def test_mc_dropout_uncertainty(dummy_model):
    estimator = MCDropoutEstimator(dummy_model, n_samples=3)
    imgs = torch.randn(2, 3, 224, 224)
    meta = torch.randn(2, 18)

    results = estimator.estimate_uncertainty(imgs, meta)
    assert results["mean_probs"].shape == (2, 7)
    assert results["epistemic_uncertainty"].shape == (2,)
    assert results["aleatoric_uncertainty"].shape == (2,)


def test_calibration_and_selective_prediction():
    logits = torch.tensor([[3.0, 0.5, -1.0, 0.0, 0.1, 0.2, -0.5], [0.2, 2.5, 0.1, -0.2, 0.0, 0.3, 0.1]])
    labels = torch.tensor([0, 1], dtype=torch.long)

    scaler = TemperatureScaler(init_temperature=1.5)
    t_val = scaler.fit(logits, labels, max_iter=10)
    assert 0.05 <= t_val <= 10.0

    probs = torch.softmax(scaler(logits), dim=-1).detach().numpy()
    ece = compute_ece(probs, labels.numpy())
    brier = compute_brier_score(probs, labels.numpy(), num_classes=7)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 2.0

    pu = compute_pointwise_uncertainty(probs[0], CLASS_NAMES)
    assert len(pu["top3"]) == 3
    assert pu["margin_12"] >= 0.0

    top3_rate = compute_top_k_capture_rate(probs, labels.numpy(), k=3)
    assert top3_rate == 1.0

    curve = compute_coverage_risk_curve(probs, labels.numpy(), coverages=[1.0, 0.5])
    assert len(curve) == 2

    rf = evaluate_specialist_review_flag(p_top1=0.32, margin_12=0.05, entropy=1.7)
    assert rf["review_recommended"] is True
    assert "High Diagnostic Uncertainty — Specialist Review Recommended." in rf["status_label"]


def test_clinical_abstain_policy():
    policy = ClinicalAbstainPolicy(
        min_confidence_threshold=0.70,
        max_epistemic_threshold=0.02,
        max_entropy_threshold=1.0,
    )
    uncertainty_dict = {
        "confidence": torch.tensor([0.45, 0.95]),
        "epistemic_uncertainty": torch.tensor([0.01, 0.005]),
        "aleatoric_uncertainty": torch.tensor([0.8, 0.2]),
    }
    decision = policy.evaluate(uncertainty_dict)
    assert decision["defer_to_specialist"][0].item() is True
    assert decision["defer_to_specialist"][1].item() is False


def test_gradcam_scorecam_and_xai_validation(dummy_model):
    cam_engine = GradCAM(dummy_model, dummy_model.convnext.model.stages[-1])
    score_engine = ScoreCAM(dummy_model, dummy_model.convnext.model.stages[-1], max_channels=4)
    imgs = torch.randn(1, 3, 224, 224)
    meta = torch.randn(1, 18)

    heatmap = cam_engine.generate(imgs, meta, target_class=4)
    score_map = score_engine.generate(imgs, meta, target_class=4)
    assert heatmap.shape == (224, 224)
    assert score_map.shape == (224, 224)
    assert 0.0 <= heatmap.min() <= heatmap.max() <= 1.0

    cam_engine.remove_hooks()
    score_engine.remove_hooks()

    orig_rgb = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    dummy_mask = np.zeros((224, 224), dtype=np.uint8)
    dummy_mask[50:170, 50:170] = 1

    blended = overlay_cam_and_contour(orig_rgb, heatmap, dummy_mask)
    assert blended.shape == (224, 224, 3)

    attr_val = evaluate_xai_attribution_mass(heatmap, dummy_mask)
    assert abs(attr_val["inside_lesion_mass_ratio"] + attr_val["outside_lesion_mass_ratio"] - 1.0) < 1e-3

    cues = compute_abcde_clinical_cues(orig_rgb, dummy_mask)
    assert "Unavailable" in cues["D_diameter_mm"]
    assert "Unavailable" in cues["E_evolution"]


def test_evaluation_metrics():
    y_true = np.array([0, 1, 2, 3, 4, 5, 6])
    y_pred = np.array([0, 1, 2, 3, 4, 5, 6])
    y_probs = np.eye(7)

    metrics = evaluate_classification_predictions(y_true, y_pred, y_probs)
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["melanoma_sensitivity"] == 1.0
    assert metrics["melanoma_specificity"] == 1.0
