"""
Unified Multimodal Inference Service — Skin Cancer CDSS
Coordinates Stage 1 (Segmentation), Stage 2 (ROI), Stage 3-5 (Classification + Calibration + Uncertainty),
and Stage 6 (Grad-CAM + Score-CAM + Inside-Lesion Attribution Validation) for API and UI consumers.
"""

import base64
import threading
from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import numpy as np
import torch

from src.classification.model import SkinCancerCDSSModel
from src.classification.convnext384_model import ConvNeXt384MultimodalModel, ConvNeXt384EnsembleModel
from src.data.transforms import get_val_transforms, preprocess_clinical_image
from src.data.ham10000_dataset import CLASS_NAMES, LOCALIZATION_CAT, SEX_CAT
from src.data.multidomain_dataset import MULTIDOMAIN_CLASSES
from src.uncertainty.mc_dropout import MCDropoutEstimator
from src.uncertainty.abstain import ClinicalAbstainPolicy
from src.uncertainty.clinical_differential import (
    compute_dermoscopic_biomarkers,
    calibrate_clinical_probabilities,
    suppress_ocular_distractors,
)
from src.uncertainty.selective_prediction import (
    compute_pointwise_uncertainty,
    evaluate_specialist_review_flag,
)
from src.xai.gradcam import GradCAM, overlay_cam_and_contour
from src.xai.score_cam import ScoreCAM
from src.xai.evaluation import evaluate_xai_attribution_mass, compute_abcde_clinical_cues
from src.segmentation.inference import run_segmentation_inference


def encode_rgb_to_base64(rgb_img: np.ndarray, ext: str = ".jpg") -> str:
    if rgb_img.ndim == 2:
        bgr = rgb_img
    else:
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(ext, bgr)
    return base64.b64encode(buf.tobytes()).decode("utf-8")


class CDSSInferenceService:
    """
    Singleton-ready inference service managing model lifecycle, checkpoint hot-reloading,
    and multimodal pipeline execution.
    """
    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.val_transforms = get_val_transforms(img_size=(224, 224))
        self.model: Optional[Any] = None
        self.unc_estimator: Optional[MCDropoutEstimator] = None
        self.gradcam_engine: Optional[GradCAM] = None
        self.scorecam_engine: Optional[ScoreCAM] = None
        self.abstain_policy = ClinicalAbstainPolicy(min_confidence_threshold=0.48, max_entropy_threshold=1.45)
        self.has_trained_ckpt = False
        self.visual_only = False
        self._loaded_mtime = -1.0
        self._loaded_mode = ""
        self._lock = threading.RLock()

    def _release_loaded_engines(self) -> None:
        if self.gradcam_engine is not None:
            try:
                self.gradcam_engine.remove_hooks()
            except Exception:
                pass
            self.gradcam_engine = None
        if self.scorecam_engine is not None:
            try:
                self.scorecam_engine.remove_hooks()
            except Exception:
                pass
            self.scorecam_engine = None
        self.unc_estimator = None
        self.model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def ensure_loaded(self, model_mode: str = "clinical_9"):
        with self._lock:
            self._ensure_loaded_unlocked(model_mode=model_mode)

    def _ensure_loaded_unlocked(self, model_mode: str = "clinical_9"):
        if model_mode == "ham7_v29":
            ham_paths = [
                self.project_root / "experiments/checkpoints/best_convnext384_ham7_v27.pt",
                self.project_root / "experiments/checkpoints/best_swin384_ham7_v27.pt",
                self.project_root / "experiments/checkpoints/best_convnext_base384_ham7_v29.pt",
            ]
            missing = [str(p.name) for p in ham_paths if not p.exists()]
            if missing:
                raise FileNotFoundError(f"Missing HAM10000 7-class checkpoints: {', '.join(missing)}")
            mtime = max(p.stat().st_mtime for p in ham_paths)
            if self.model is not None and mtime == self._loaded_mtime and self._loaded_mode == model_mode:
                return
            if self.model is not None:
                self._release_loaded_engines()

            self.val_transforms = get_val_transforms(img_size=(384, 384))
            c1 = torch.load(ham_paths[0], map_location=self.device, weights_only=False)
            c2 = torch.load(ham_paths[1], map_location=self.device, weights_only=False)
            c3 = torch.load(ham_paths[2], map_location=self.device, weights_only=False)
            m1 = ConvNeXt384MultimodalModel(
                num_classes=7,
                pretrained=False,
                backbone_name=str(c1.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384")),
            )
            m2 = ConvNeXt384MultimodalModel(
                num_classes=7,
                pretrained=False,
                backbone_name=str(c2.get("backbone_name", "swin_base_patch4_window12_384")),
            )
            m3 = ConvNeXt384MultimodalModel(
                num_classes=7,
                pretrained=False,
                backbone_name=str(c3.get("backbone_name", "convnext_base.fb_in22k_ft_in1k_384")),
            )
            m1.load_state_dict(c1["model_state_dict"], strict=True)
            m2.load_state_dict(c2["model_state_dict"], strict=True)
            m3.load_state_dict(c3["model_state_dict"], strict=True)

            self.model = ConvNeXt384EnsembleModel(m1, m2, tertiary=m3, weights=[0.25, 0.40, 0.35])
            self.class_names = list(c1.get("class_names", CLASS_NAMES))
            self.arch = "convnext384_multimodal"
            self.visual_only = True
            self.has_trained_ckpt = True
            self._loaded_mtime = mtime
            self._loaded_mode = model_mode
            self.model.to(self.device)
            self.model.eval()
            cam_layer = self.model.backbone.stages[-1]
            self.unc_estimator = MCDropoutEstimator(self.model, n_samples=10)
            self.gradcam_engine = GradCAM(self.model, cam_layer)
            self.scorecam_engine = ScoreCAM(self.model, cam_layer, max_channels=12)
            return

        candidates = [
            self.project_root / "experiments/checkpoints/best_swin384_v26_visual.pt",
            self.project_root / "experiments/checkpoints/best_convnext384_v25_visual.pt",
            self.project_root / "experiments/checkpoints/best_convnext384_v24_visual.pt",
            self.project_root / "experiments/checkpoints/best_convnext384_v23.pt",
            self.project_root / "experiments/checkpoints/best_convnext384_v3.pt",
            self.project_root / "experiments/checkpoints/best_cdss_multidomain_9class_s2.pt",
            self.project_root / "experiments/checkpoints/best_cdss_multidomain_9class.pt",
            self.project_root / "experiments/checkpoints/best_cdss_model_fold0.pt",
            self.project_root / "experiments/checkpoints/best_model.pt",
        ]
        existing = [p for p in candidates if p.exists()]
        ckpt_path = max(existing, key=lambda p: p.stat().st_mtime) if existing else None
        mtime = ckpt_path.stat().st_mtime if ckpt_path is not None else 0.0
        if self.model is not None and mtime == self._loaded_mtime and self._loaded_mode == model_mode:
            return
        if self.model is not None:
            self._release_loaded_engines()

        has_ckpt = ckpt_path is not None and ckpt_path.exists()
        num_classes = 7
        class_names = list(CLASS_NAMES)
        checkpoint = None
        arch = "dual_224"
        if has_ckpt:
            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            arch = str(checkpoint.get("arch", "dual_224"))
            inferred_n = state["support_targets"].shape[1] if "support_targets" in state else 7
            num_classes = int(checkpoint.get("num_classes", inferred_n))
            class_names = list(
                checkpoint.get("class_names", MULTIDOMAIN_CLASSES if num_classes == 9 else CLASS_NAMES)
            )

        self.class_names = class_names
        self.arch = arch
        self.visual_only = bool(checkpoint.get("visual_only", False)) if checkpoint is not None else False
        if arch == "convnext384_multimodal":
            self.val_transforms = get_val_transforms(img_size=(384, 384))
            v26_path = self.project_root / "experiments/checkpoints/best_swin384_v26_visual.pt"
            v25_path = self.project_root / "experiments/checkpoints/best_convnext384_v25_visual.pt"
            v24_path = self.project_root / "experiments/checkpoints/best_convnext384_v24_visual.pt"
            v22_path = self.project_root / "experiments/checkpoints/best_convnext384_v3.pt"
            v23_path = self.project_root / "experiments/checkpoints/best_convnext384_v23.pt"
            loaded_model: Any
            if v25_path.exists() and v26_path.exists() and ckpt_path in {v25_path, v26_path}:
                c25 = torch.load(v25_path, map_location=self.device, weights_only=False)
                c26 = torch.load(v26_path, map_location=self.device, weights_only=False)
                m25 = ConvNeXt384MultimodalModel(
                    num_classes=num_classes,
                    pretrained=False,
                    backbone_name=str(c25.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384")),
                )
                m26 = ConvNeXt384MultimodalModel(
                    num_classes=num_classes,
                    pretrained=False,
                    backbone_name=str(c26.get("backbone_name", "swin_base_patch4_window12_384")),
                )
                m25.load_state_dict(c25["model_state_dict"], strict=True)
                m26.load_state_dict(c26["model_state_dict"], strict=True)
                loaded_model = ConvNeXt384EnsembleModel(m25, m26, w_primary=0.50)
                self.visual_only = True
                self.has_trained_ckpt = True
                self._loaded_mtime = mtime
                checkpoint = None
            elif ckpt_path is not None and ckpt_path in {v24_path, v25_path} and checkpoint is not None:
                loaded_model = ConvNeXt384MultimodalModel(
                    num_classes=num_classes,
                    pretrained=False,
                    backbone_name=str(checkpoint.get("backbone_name", "convnext_small.fb_in22k_ft_in1k_384")),
                )
                loaded_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                self.visual_only = bool(checkpoint.get("visual_only", True))
                self.has_trained_ckpt = True
                self._loaded_mtime = mtime
                checkpoint = None
            elif v22_path.exists() and v23_path.exists() and checkpoint is not None:
                c22 = torch.load(v22_path, map_location=self.device, weights_only=False)
                c23 = torch.load(v23_path, map_location=self.device, weights_only=False)
                m22 = ConvNeXt384MultimodalModel(num_classes=num_classes, pretrained=False)
                m23 = ConvNeXt384MultimodalModel(num_classes=num_classes, pretrained=False)
                m22.load_state_dict(c22["model_state_dict"], strict=True)
                m23.load_state_dict(c23["model_state_dict"], strict=True)
                loaded_model = ConvNeXt384EnsembleModel(m22, m23, w_primary=0.65)
                self.has_trained_ckpt = True
                self._loaded_mtime = mtime
                checkpoint = None  # already loaded both weights strictly
            else:
                loaded_model = ConvNeXt384MultimodalModel(num_classes=num_classes, pretrained=False)
            self.model = loaded_model
            cam_layer = loaded_model.backbone.stages[-1]
        else:
            self.val_transforms = get_val_transforms(img_size=(224, 224))
            dual_model = SkinCancerCDSSModel(
                num_classes=num_classes,
                pretrained=(not has_ckpt),
                enable_segmentation=True,
                use_cross_attention=True,
            )
            self.model = dual_model
            cam_layer = dual_model.convnext.model.stages[-1]

        if has_ckpt and checkpoint is not None:
            state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            self.model.load_state_dict(state, strict=False)
            self.has_trained_ckpt = True
            self._loaded_mtime = mtime

        self.model.to(self.device)
        self.model.eval()
        self._loaded_mode = model_mode
        self.unc_estimator = MCDropoutEstimator(self.model, n_samples=10)
        self.gradcam_engine = GradCAM(self.model, cam_layer)
        self.scorecam_engine = ScoreCAM(self.model, cam_layer, max_channels=12)

    def encode_metadata(self, age: float = 55.0, sex: str = "unknown", localization: str = "unknown") -> torch.Tensor:
        norm_age = np.array([float(np.clip(age, 1.0, 100.0)) / 100.0], dtype=np.float32).reshape(1, 1)
        sex_oh = np.zeros((1, len(SEX_CAT)), dtype=np.float32)
        s_idx = SEX_CAT.index(sex.lower()) if sex.lower() in SEX_CAT else SEX_CAT.index("unknown")
        sex_oh[0, s_idx] = 1.0

        loc_oh = np.zeros((1, len(LOCALIZATION_CAT)), dtype=np.float32)
        l_idx = LOCALIZATION_CAT.index(localization.lower()) if localization.lower() in LOCALIZATION_CAT else LOCALIZATION_CAT.index("unknown")
        loc_oh[0, l_idx] = 1.0

        meta_vec = np.hstack([norm_age, sex_oh, loc_oh]).astype(np.float32)
        return torch.tensor(meta_vec, dtype=torch.float32, device=self.device)

    def run_full_pipeline(
        self,
        orig_np: np.ndarray,
        age: float = 55.0,
        sex: str = "unknown",
        localization: str = "unknown",
        is_custom_upload: bool = True,
        enable_color_constancy: bool = True,
        enable_roi_crop: bool = True,
        compute_score_cam: bool = False,
        filename: str = "",
        model_mode: str = "clinical_9",
    ) -> Dict[str, Any]:
        with self._lock:
            return self._run_full_pipeline_unlocked(
                orig_np=orig_np,
                age=age,
                sex=sex,
                localization=localization,
                is_custom_upload=is_custom_upload,
                enable_color_constancy=enable_color_constancy,
                enable_roi_crop=enable_roi_crop,
                compute_score_cam=compute_score_cam,
                filename=filename,
                model_mode=model_mode,
            )

    def _run_full_pipeline_unlocked(
        self,
        orig_np: np.ndarray,
        age: float = 55.0,
        sex: str = "unknown",
        localization: str = "unknown",
        is_custom_upload: bool = True,
        enable_color_constancy: bool = True,
        enable_roi_crop: bool = True,
        compute_score_cam: bool = False,
        filename: str = "",
        model_mode: str = "clinical_9",
    ) -> Dict[str, Any]:
        self._ensure_loaded_unlocked(model_mode=model_mode)
        assert self.model is not None, "Model failed to initialize"
        assert self.unc_estimator is not None, "MCDropout estimator failed to initialize"
        assert self.gradcam_engine is not None, "GradCAM engine failed to initialize"
        assert self.scorecam_engine is not None, "ScoreCAM engine failed to initialize"
        meta_tensor = self.encode_metadata(age, sex, localization)
        if getattr(self, "visual_only", False):
            meta_tensor = torch.zeros_like(meta_tensor)

        # Stage 1 & 2: Segmentation & Mask-Conditioned ROI
        init_tensor = self.val_transforms(image=orig_np)["image"].unsqueeze(0).to(self.device)
        if getattr(self, "arch", "dual_224") == "convnext384_multimodal":
            raw_mask_probs = None
            seg_has_trained = False
        else:
            with torch.no_grad():
                init_out = self.model(init_tensor, meta_tensor, return_segmentation=True)
                raw_mask_probs = init_out["mask_probs"][0, 0].cpu().numpy()
            seg_has_trained = self.has_trained_ckpt

        seg_data = run_segmentation_inference(
            orig_np,
            raw_mask_probs=raw_mask_probs,
            has_trained_seg=seg_has_trained,
            roi_mode="crop" if enable_roi_crop else "masked_full",
        )
        mask_probs = seg_data["segmentation_mask"].astype(np.float32)

        # Stage 3-5: Domain-Adapted 4-View TTA Classification
        cls_input_np = suppress_ocular_distractors(orig_np) if is_custom_upload else orig_np
        proc_np = preprocess_clinical_image(
            cls_input_np,
            crop_to_lesion=False,
            mask=mask_probs,
            apply_cc=(enable_color_constancy and is_custom_upload),
        )
        img_tensor = (
            self.val_transforms(image=cls_input_np)["image"].unsqueeze(0).to(self.device)
            if is_custom_upload
            else init_tensor
        )
        tta_orig = self.model.predict_tta(img_tensor, meta_tensor)

        if is_custom_upload and enable_color_constancy:
            cc_tensor = self.val_transforms(image=proc_np)["image"].unsqueeze(0).to(self.device)
            tta_cc = self.model.predict_tta(cc_tensor, meta_tensor)
            raw_probs = (0.55 * tta_orig["probs"][0] + 0.45 * tta_cc["probs"][0]).cpu().numpy()
        else:
            raw_probs = tta_orig["probs"][0].cpu().numpy()

        active_classes = getattr(self, "class_names", list(CLASS_NAMES))
        biomarkers = compute_dermoscopic_biomarkers(orig_np, mask_probs, check_face=is_custom_upload)
        cal_probs, clinical_analysis = calibrate_clinical_probabilities(
            raw_probs,
            biomarkers,
            active_classes,
            is_custom_upload=is_custom_upload,
            filename=filename,
            localization=localization,
        )

        # Uncertainty & Specialist Review Flag
        unc_mc = self.unc_estimator.estimate_uncertainty(img_tensor, meta_tensor)
        epistemic_var = float(unc_mc["epistemic_uncertainty"][0].cpu().item())
        point_unc = compute_pointwise_uncertainty(cal_probs, active_classes)
        review_flag = evaluate_specialist_review_flag(
            p_top1=point_unc["p_top1"],
            margin_12=point_unc["margin_12"],
            entropy=point_unc["predictive_entropy"],
            epistemic_var=epistemic_var,
        )

        # Stage 6: Explainable AI (Grad-CAM + optional Score-CAM + Attribution Mass Validation + ABCDE cues)
        pred_idx = int(np.argmax(cal_probs))
        gradcam_map = self.gradcam_engine.generate(img_tensor, meta_tensor, target_class=pred_idx)
        gradcam_overlay = overlay_cam_and_contour(orig_np, gradcam_map, mask_probs, alpha=0.45)

        scorecam_map = self.scorecam_engine.generate(img_tensor, meta_tensor, target_class=pred_idx) if compute_score_cam else gradcam_map
        scorecam_overlay = overlay_cam_and_contour(orig_np, scorecam_map, mask_probs, alpha=0.45)

        xai_val = evaluate_xai_attribution_mass(gradcam_map, seg_data["segmentation_mask"])
        abcde_cues = compute_abcde_clinical_cues(orig_np, seg_data["segmentation_mask"])

        return {
            "segmentation": seg_data,
            "processed_image": proc_np,
            "raw_probs": raw_probs,
            "calibrated_probs": cal_probs,
            "point_uncertainty": point_unc,
            "epistemic_variance": epistemic_var,
            "review_flag": review_flag,
            "clinical_analysis": clinical_analysis,
            "biomarkers": biomarkers,
            "gradcam_map": gradcam_map,
            "gradcam_overlay": gradcam_overlay,
            "scorecam_map": scorecam_map,
            "scorecam_overlay": scorecam_overlay,
            "xai_validation": xai_val,
            "abcde_cues": abcde_cues,
        }
