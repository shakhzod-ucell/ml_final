# Online Shoppers Purchasing Intention Prediction

Binary classification project predicting whether an online browsing session ends in a purchase (`Revenue ∈ {False, True}`) using the UCI **Online Shoppers Purchasing Intention** dataset. The original dataset contains `12,330` sessions and `17` candidate predictors. After removing `125` exact duplicate non-purchase sessions, the analysis uses `12,205` sessions with an approximately `15.6%` purchase rate.

## Repository Structure

```text
.
├── 01_data_preprocessing.ipynb       # Data audit, EDA, deduplication and stratified splits
├── 02_modeling_evaluation.ipynb      # Feature engineering, models, CV, tuning, evaluation and experiments
├── REPORT.md                         # Full written analysis
├── REPORT.pdf                        # Final 6–10 page report
├── ML_Presentation.pptx              # Editable presentation
├── ML_Presentation.pdf               # Final 10–15 slide presentation PDF
├── TEAM_CONTRIBUTIONS.md             # Team responsibilities and AI-assistance statement
├── online_shoppers_intention.csv     # Raw UCI dataset
├── requirements.txt                  # Python dependencies
├── data/                             # Train/validation/test splits and evaluation outputs
├── figures/                          # EDA and model-evaluation figures
└── models/                           # Saved fitted scikit-learn pipelines
```

## Dataset Source

UCI Machine Learning Repository — **Online Shoppers Purchasing Intention Dataset**.

## Approach Summary

1. **Data quality and exploratory analysis**
   - Analysed all 17 candidate predictors and the binary `Revenue` target.
   - Removed `125` exact duplicate sessions, leaving `12,205` observations.
   - Confirmed no missing values in the raw dataset.
   - Examined class imbalance, PageValues, seasonality, visitor type, correlations and skewness.

2. **Train / validation / test design**
   - Stratified split: `70% / 15% / 15%`.
   - Train: `8,543` sessions.
   - Validation: `1,831` sessions.
   - Test: `1,831` sessions.
   - The held-out test set was not used for model or threshold selection.

3. **Models**
   - **DummyClassifier** (`strategy="prior"`) as a no-skill baseline.
   - **Logistic Regression** as an interpretable learned model.
   - **Random Forest** as a non-linear ensemble model.

4. **Feature engineering**
   - `Total_Pages`
   - `Total_Duration`
   - `Avg_Product_Duration`
   - `Exit_Minus_Bounce`
   - `Has_PageValues`

5. **Hyperparameter tuning**
   - Logistic Regression: `GridSearchCV` over `C` and `class_weight`.
   - Random Forest: `RandomizedSearchCV` over `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` and `class_weight`.
   - Selection objective: PR-AUC (`average_precision`) using 5-fold stratified cross-validation.

## Cross-Validation Results

| Model | CV PR-AUC | CV ROC-AUC | CV F1 @ 0.50 |
|---|---:|---:|---:|
| Dummy Baseline | `0.1564 ± 0.0002` | `0.5000 ± 0.0000` | `0.0000 ± 0.0000` |
| Logistic Regression — untuned | `0.7016 ± 0.0237` | `0.9167 ± 0.0084` | `0.6371 ± 0.0212` |
| Logistic Regression — tuned | `0.7043 ± 0.0222` | `0.9172 ± 0.0083` | `0.6380 ± 0.0211` |
| Random Forest — tuned | **`0.7567 ± 0.0187`** | **`0.9297 ± 0.0067`** | **`0.6406 ± 0.0236`** |

Best Logistic Regression parameters: `C=0.1`, `class_weight=None`.

Best Random Forest parameters: `n_estimators=200`, `max_depth=10`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight=None`.

## Key Results — Untouched Holdout Test Set (`n=1,831`)

| Model | Operating Point | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Log Loss | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Baseline | Default | `0.500` | `0.5000` | `0.1562` | `0.0000` | `0.0000` | `0.0000` | `0.8438` | `0.4333` | `0.1318` |
| Logistic Regression | Default | `0.500` | `0.9152` | `0.6875` | `0.6529` | `0.7045` | `0.6084` | `0.8990` | `0.2490` | `0.0744` |
| Random Forest | Default | `0.500` | **`0.9288`** | **`0.7449`** | `0.6654` | `0.7500` | `0.5979` | `0.9061` | **`0.2341`** | **`0.0700`** |
| Logistic Regression | OOF Best-F1 | `0.250` | `0.9152` | `0.6875` | `0.6801` | `0.6094` | `0.7692` | `0.8869` | `0.2490` | `0.0744` |
| Random Forest | OOF Best-F1 | `0.345` | **`0.9288`** | **`0.7449`** | **`0.6870`** | `0.6350` | `0.7483` | `0.8935` | **`0.2341`** | **`0.0700`** |

Random Forest is selected as the final model because it has the strongest ranking performance and probability quality across cross-validation and the untouched holdout set.

## Independent Experiments

- **Temporal shift:** train on Feb–Oct and evaluate on Nov–Dec. Random Forest PR-AUC decreases from `0.7449` to `0.6712`, showing sensitivity to seasonal distribution shift and the need for recalibration.
- **No-PageValues ablation:** after removing `PageValues` and `Has_PageValues` and re-tuning the pipelines, Random Forest PR-AUC decreases to `0.3821`. This confirms that production use must verify that `PageValues` is available at the intended prediction time.

## Reproducing the Results

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in this order:

1. `01_data_preprocessing.ipynb`
2. `02_modeling_evaluation.ipynb`

For a clean reproducibility check, restart the kernel and run all cells from top to bottom.

## Saved Final Model

```python
import joblib
import pandas as pd

model = joblib.load("models/random_forest_pipeline.joblib")
test_df = pd.read_csv("data/test_raw.csv")
X_test = test_df.drop(columns=["Revenue"])

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.345).astype(int)
```

The threshold `0.345` was selected from out-of-fold development predictions, not from the final test set.
