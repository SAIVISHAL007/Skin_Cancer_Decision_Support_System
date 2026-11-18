# Experiment Protocol & Research Questions (RQ1–RQ7)

## 1. Research Questions Mapping

Every experiment in this repository maps directly to one of the seven core research questions (Section 18):

| Research Question | Scientific Hypothesis Investigated | Experiment / Script |
| :--- | :--- | :--- |
| **RQ1** | Does lesion segmentation improve downstream classification compared with raw-image classification? | `Baseline D` vs. `Baseline C` & `Ablation 1 (No Seg vs Seg)` |
| **RQ2** | Does predicted mask-conditioned ROI processing ($I \odot M$) reduce sensitivity to background artifacts? | `Ablation 2 (Raw vs Masked Full vs Cropped ROI)` |
| **RQ3** | Does combining local ConvNeXt and global Swin representations improve classification over either branch alone? | `Baseline E` vs. `Baseline C (Swin)` & `Baseline D (ConvNeXt)` |
| **RQ4** | Does authentic clinical metadata (`age`, `sex`, `localization`) improve classification and calibration? | `Baseline F` vs. `Baseline E` & `Ablation 5 (With vs Without Metadata)` |
| **RQ5** | Does cross-attention fusion improve performance compared with simple concatenation? | `Proposed System` vs. `Baseline F (Concatenation)` |
| **RQ6** | Does probability calibration and uncertainty-aware selective prediction reduce risk on ambiguous cases? | `Ablation 8 & 9` (`src/classification/calibration.py`, `selective_prediction.py`) |
| **RQ7** | Do XAI methods (Grad-CAM / Score-CAM) demonstrate greater attribution mass inside lesion boundaries than outside? | `Ablation 10` (`src/xai/evaluation.py` Inside-vs-Outside Mass Ratio) |

---

## 2. Controlled Experimental Conditions

- **Dataset & Split:** All baselines and ablations use identical `StratifiedGroupKFold` partitions (`Fold 0`, persisted in `experiments/configs/fold_assignments.json`) with zero `lesion_id` leakage.
- **Preprocessing & Augmentation:**
  - Training images receive stochastic flips, $90^\circ$ rotations, affine shift-scale-rotate, color jitter/CLAHE, and coarse dropout (`get_train_transforms`).
  - Validation/test images receive deterministic resizing (`224x224`) and ImageNet normalization (`get_val_transforms`) only.
- **Hardware Profile:** Resource-constrained mode configured for NVIDIA GeForce RTX 3050 (6 GB VRAM) using mixed precision (`torch.cuda.amp`), `ConvNeXt-Tiny` + `Swin-Tiny`, and batch size `16`.

---

## 3. Reproducible Execution Commands

```powershell
# 1. Verify environment, CUDA, and package versions
python scripts/check_env.py

# 2. Verify zero-leakage StratifiedGroupKFold splits and run unit tests
pytest tests/unit/

# 3. Train the multimodal multi-task CDSS model
python scripts/train_multimodal.py --epochs 4 --batch_size 16 --max_train_batches 80

# 4. Run controlled ablation studies & generate all tables/figures
python scripts/run_ablations.py --experiment all --epochs 2
python scripts/generate_report.py

# 5. Launch FastAPI backend or Streamlit Decision-Support UI
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run ui/app.py
```
