# Experimental Evaluation & Zero-Leakage Benchmark Summary

- **Held-Out Evaluation Samples (`Fold-0 Val`, 0 lesion overlap)**: `1600` (+ `397` disjoint calibration split)
- **Overall Accuracy**: `80.37%`
- **Balanced Accuracy**: `79.99%`
- **Macro F1-Score**: `75.53%`
- **Weighted F1-Score**: `81.67%`
- **Macro ROC-AUC**: `0.9654`
- **TOP-3 Differential Capture Rate**: `98.69%`
- **Melanoma Sensitivity**: `77.40%`
- **Calibrated ECE**: `0.0509` (vs Uncalibrated `0.0734`, T=`1.26`)

All CSV tables (`table1`–`table8`) and figures (`fig1`–`fig6`) are empirically measured with zero train/val leakage.
