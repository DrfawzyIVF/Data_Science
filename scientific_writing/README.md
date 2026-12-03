# Scientific Writing — BRFSS Diabetes Risk Analysis

End-to-end scientific writing package built on the balanced BRFSS 2015 diabetes indicators dataset in this repository.

## Contents

| Path | Description |
| --- | --- |
| `manuscript/diabetes_risk_prediction_manuscript.md` | IMRAD manuscript (abstract → conclusions) |
| `run_analysis.py` | Reproducible analysis + figure generation |
| `analysis_results.json` | Numeric results used in the manuscript |
| `figures/` | Figures 1–8 (PNG, 200 dpi) |
| `requirements.txt` | Python dependencies |

## Quick start

```bash
pip install -r scientific_writing/requirements.txt
python scientific_writing/run_analysis.py
```

The script expects `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` at the repository root.

## Key findings (held-out test set)

- **Best model:** Gradient Boosting (AUC **0.830**, accuracy **0.753**, recall **0.795**)
- **Top predictors:** General health, high blood pressure, BMI, age, high cholesterol
- **Strong crude associations:** HighBP OR ≈ 5.1; DiffWalk OR ≈ 3.8; HeartDiseaseorAttack OR ≈ 3.7

See the manuscript for methods, tables, limitations, and figure legends.
