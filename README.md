# Online Shoppers Purchasing Intention Prediction

Binary classification project predicting whether an online browsing session ends in a purchase (`Revenue ∈ {False, True}`) using the UCI **Online Shoppers Purchasing Intention** dataset (`12,330` sessions, `17` features, `15.6%` purchase rate after deduplication).

## Repository Structure

```text
.
├── 01_data_preprocessing.ipynb       # EDA, deduplication, stratified splits, baseline preprocessor
├── 02_modeling_evaluation.ipynb      # Feature engineering, CV pipelines, Logistic Regression vs. Random Forest
├── REPORT.md                         # Detailed methodology, comparison metrics, slice & stress tests
├── online_shoppers_intention.csv     # Raw dataset
├── requirements.txt                  # Python dependencies
├── data/                             # Train/val/test CSV splits, processed arrays, evaluation CSV
├── figures/                          # Saved EDA and model evaluation plots
└── models/                           # Fitted end-to-end scikit-learn Pipeline artifacts (.joblib)
```

## Approach Summary

1. **Data Quality & Splitting ([`01_data_preprocessing.ipynb`](01_data_preprocessing.ipynb)):**
   - Removed `125` exact duplicate sessions (all `Revenue=False`), leaving `12,205` sessions (`15.63%` positive rate, `5.4 : 1` imbalance).
   - Created stratified `70% / 15% / 15%` splits (`train_raw.csv`, `val_raw.csv`, `test_raw.csv`).

2. **Modeling & Evaluation ([`02_modeling_evaluation.ipynb`](02_modeling_evaluation.ipynb)):**
   - Built leakage-free `sklearn.pipeline.Pipeline` workflows with a custom row-wise `SessionFeatureEngineer` (`Total_Pages`, `Total_Duration`, `Avg_Product_Duration`, `Exit_Minus_Bounce`, `Has_PageValues`) and model-specific `ColumnTransformer` preprocessing.
   - Tuned **Logistic Regression** and **Random Forest** inside 5-fold `StratifiedKFold` CV (`10,374` dev rows) optimizing **PR-AUC (`average_precision`)**.
   - Selected decision thresholds strictly from 5-fold out-of-fold (OOF) predictions rather than the default `0.50` cutoff.
   - Evaluated once on the untouched holdout set (`1,831` rows) with 1,000-sample bootstrap 95% confidence intervals, calibration analysis, subgroup slice metrics, a temporal-shift check (`Feb–Oct` → `Nov–Dec`), and a no-`PageValues` leakage ablation.

## Key Results (Untouched Holdout Test Set, `n = 1,831`)

| Model | Operating Point | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | Log Loss | Brier Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Default (`0.50`) | `0.500` | `0.9152` | `0.6875` | `0.6529` | `0.7045` | `0.6084` | `0.2490` | `0.0744` |
| Random Forest | Default (`0.50`) | `0.500` | `0.9286` | `0.7446` | `0.6628` | `0.7489` | `0.5944` | `0.2342` | `0.0700` |
| Logistic Regression | OOF Best-F1 | `0.250` | `0.9152` | `0.6875` | `0.6801` | `0.6094` | `0.7692` | `0.2490` | `0.0744` |
| **Random Forest** | **OOF Best-F1** | `0.350` | **`0.9286`** | **`0.7446`** | **`0.6892`** | `0.6388` | `0.7483` | **`0.2342`** | **`0.0700`** |

See [`REPORT.md`](REPORT.md) for the complete analysis, bootstrap confidence intervals, subgroup slice breakdown, and stress test findings.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run [`01_data_preprocessing.ipynb`](01_data_preprocessing.ipynb) followed by [`02_modeling_evaluation.ipynb`](02_modeling_evaluation.ipynb), or load the saved pipeline directly:

```python
import joblib
import pandas as pd

model = joblib.load("models/random_forest_pipeline.joblib")
test_df = pd.read_csv("data/test_raw.csv").drop(columns=["Revenue"])
probs = model.predict_proba(test_df)[:, 1]
preds = (probs >= 0.350).astype(int)
```
