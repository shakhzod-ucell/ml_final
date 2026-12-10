# Online Shoppers Purchasing Intention — Modeling & Evaluation Report

**Objective:** Predict whether an online browsing session results in a purchase (`Revenue ∈ {False, True}`), comparing a simple **DummyClassifier baseline** with two learned machine-learning models: **Logistic Regression** and **Random Forest**.

**Project Files:**
- Exploratory analysis & initial splits: [`01_data_preprocessing.ipynb`](01_data_preprocessing.ipynb)
- Modeling, cross-validation, & evaluation: [`02_modeling_evaluation.ipynb`](02_modeling_evaluation.ipynb)
- Saved model pipelines: [`models/logistic_regression_pipeline.joblib`](models/logistic_regression_pipeline.joblib), [`models/random_forest_pipeline.joblib`](models/random_forest_pipeline.joblib)
- Evaluation summary table: [`data/model_evaluation_summary.csv`](data/model_evaluation_summary.csv)

---

## 1. Dataset Audit & Key Challenges

Before training any models, I audited [`online_shoppers_intention.csv`](online_shoppers_intention.csv) to identify structural issues that affect training and evaluation:

1. **Class Imbalance (`5.4 : 1` skew):**
   - Raw dataset: `12,330` sessions (`10,422` non-purchase `84.53%`, `1,908` purchase `15.47%`).
   - After removing exact duplicates: `12,205` sessions (`10,297` non-purchase `84.37%`, `1,908` purchase `15.63%`).
   - Because `84.4%` of sessions do not end in a purchase, raw accuracy is misleading (an all-`False` predictor scores `84.4%` accuracy with `0.00` recall/F1), and the default `0.50` probability threshold under-predicts buyers.

2. **Majority-Class Duplicates & Label Consistency:**
   - All `125` duplicate rows (`201` rows belonging to duplicate groups) have `Revenue = False`. Removing them before splitting eliminates redundant negative sessions while leaving `0` missing values and `0` contradictory rows (identical features with conflicting labels).

3. **Zero-Inflation, Skewness & the `PageValues == 0` Sub-Cohort:**
   - Numeric session counts and durations are heavily zero-inflated and right-skewed: `PageValues` is `0.0` for `88.42%` of non-purchases vs. `19.39%` of purchases (`370` buyers); `SpecialDay` is `0.0` for `88.62%` (`False`) and `95.96%` (`True`); `Informational` is `0.0` for `80.40%` (`False`) and `67.87%` (`True`).
   - Sessions with `PageValues > 0` convert at **`56.34%`** (`1,538 / 2,730`), whereas sessions with `PageValues == 0` convert at only **`3.91%`** (`370 / 9,475`).
   - Because `PageValues` reflects value attributed to pages visited prior to an e-commerce transaction, it is both the strongest predictor and a potential target-leakage risk if it is unavailable mid-session in deployment.

4. **Missing Months, Rare Categories & Resampling Choice:**
   - `Month` contains no records for `Jan` or `Apr`, and `Feb` has only `3` purchases out of `181` sessions (`1.7%`).
   - `OperatingSystems`, `Browser`, and `TrafficType` contain very small categories (`1–40` sessions, some with `0` purchases).
   - Because `47` of the `58` encoded features are one-hot categorical indicators and numeric durations are zero-inflated, I avoided standard Euclidean SMOTE (which interpolates invalid fractional values across one-hot vectors). Instead, I kept the true class distribution, tested `class_weight` inside cross-validation, and tuned decision thresholds on out-of-fold validation probabilities.

---

## 2. Approach & Pipeline Design

### 2.1 Reproducibility & Data Splitting
- I fixed all random seeds (`RANDOM_STATE = 42` across `PYTHONHASHSEED`, `random`, `numpy`, and all scikit-learn estimators/splitters) and recorded the environment (`Python 3.13.11`, `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.9.1`) along with the SHA-256 hash of `online_shoppers_intention.csv` (`b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`).
- I combined the `70%` training and `15%` validation splits from Part 1 into an `85%` development set (`10,374` rows, `1,622` positives = `15.635%`) for 5-fold Stratified Cross-Validation, hyperparameter tuning, and threshold optimization, while keeping the `15%` test set (`1,831` rows, `286` positives = `15.620%`) completely untouched until final evaluation.

### 2.2 Leakage-Free Feature Engineering & Preprocessing Pipelines
To prevent any data leakage between training and validation folds, I wrapped all feature engineering and preprocessing inside end-to-end `sklearn.pipeline.Pipeline` objects so every transformer fits on training folds only.

I built a deterministic row-wise transformer (`SessionFeatureEngineer`) adding five domain features:
- `Total_Pages = Administrative + Informational + ProductRelated`
- `Total_Duration = Administrative_Duration + Informational_Duration + ProductRelated_Duration`
- `Avg_Product_Duration = ProductRelated_Duration / max(ProductRelated, 1)`
- `Exit_Minus_Bounce = max(ExitRates - BounceRates, 0.0)`
- `Has_PageValues = (PageValues > 0).astype(int)`

Each model received preprocessing suited to its assumptions via `ColumnTransformer`:
- **Logistic Regression pipeline:** `log1p` transform + `StandardScaler` on numeric features; `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01)` on categoricals (`Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`); passthrough binary flags (`Weekend`, `Has_PageValues`).
- **Random Forest pipeline:** Numeric features passed unscaled (decision trees are invariant to monotonic scaling); the same `OneHotEncoder` for categoricals; passthrough binary flags.

### 2.3 Model Selection & Hyperparameter Tuning
To pair Logistic Regression with a simpler, interpretable classical model, I compared three model levels: a simple no-skill **DummyClassifier** baseline, **Logistic Regression** as an interpretable learned classifier, and **Random Forest** as a non-linear ensemble classifier.

The DummyClassifier uses only the training-class prior and ignores the input features. It provides an important reference point for this imbalanced dataset: although predicting only the majority class achieves approximately 84% accuracy, it produces zero recall and zero F1 for purchase sessions.

Logistic Regression was selected as the interpretable learned model, while Random Forest was selected as the non-linear model because it can capture threshold effects and interactions between browsing behaviour, PageValues, bounce/exit rates, session characteristics, and seasonality.

I tuned both full pipelines inside `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` optimizing **PR-AUC (`average_precision`)**:
- **Logistic Regression (`GridSearchCV` over `C` and `class_weight`):**
  Selected `clf__C = 0.1`, `clf__class_weight = None` (`5-fold CV PR-AUC = 0.7043 ± 0.0222`).
- **Random Forest (`RandomizedSearchCV`, 24 iterations):**
  Selected `n_estimators = 200`, `max_depth = 10`, `min_samples_leaf = 2`, `max_features = "sqrt"`, `class_weight = None` (`5-fold CV PR-AUC = 0.7567 ± 0.0187`).

Some class-weighted Random Forest settings increased default-threshold F1, but the unweighted configuration achieved the highest PR-AUC, which was the predefined tuning objective. I therefore retained the unweighted model and paired it with out-of-fold threshold tuning.

---

## 3. How I Compared the Models

I evaluated and compared Logistic Regression and Random Forest across five complementary dimensions:

1. **5-Fold Cross-Validation Mean ± Std:** Checking whether improvements hold consistently across folds (`CV PR-AUC`, `CV ROC-AUC`, `CV F1@0.50`).
2. **Holdout Test Evaluation Across Three Threshold Policies:** To avoid test-set leakage, I computed **5-fold out-of-fold (OOF)** predicted probabilities on the development set (`cross_val_predict`) and selected two data-driven cutoffs alongside the default `0.50`:
   - **OOF Best-F1 cutoff:** `0.250` (LR) and `0.345` (RF).
   - **OOF Precision ≥ 0.70 cutoff:** `0.486` (LR) and `0.439` (RF) — the lowest threshold reaching at least `70%` validation precision to maximize recall under a controlled false-alarm rate.
3. **Bootstrap Confidence Intervals (1,000 Test Resamples):** Estimating `95%` confidence intervals for `ROC-AUC`, `PR-AUC`, `F1`, and the paired difference `RF - LR` (`P(RF > LR)`).
4. **Probability Calibration:** Comparing `Log Loss`, `Brier Score`, and 10-bin reliability diagrams.
5. **Subgroup Slices & Robustness Stress Tests:**
   - **Subgroup slices:** Evaluating performance separately on `PageValues == 0`, `PageValues > 0`, `New_Visitor`, `Returning_Visitor`, `Month == Nov`, and `Other Months`.
   - **Temporal shift test:** Training on `Feb–Oct` (`7,517` sessions, `12.6%` positive) and testing on `Nov–Dec` (`4,688` sessions, `20.8%` positive).
   - **`PageValues` leakage ablation:** Re-tuning and evaluating both pipelines without `PageValues` and `Has_PageValues`.

---

## 4. Results

### 4.1 5-Fold Stratified Cross-Validation (`n = 10,374`)

| Model | CV PR-AUC (mean ± std) | CV ROC-AUC (mean ± std) | CV F1 @ 0.50 (mean ± std) |
|---|---:|---:|---:|
| Dummy Baseline (`prior`) | `0.1564 ± 0.0002` | `0.5000 ± 0.0000` | `0.0000 ± 0.0000` |
| Logistic Regression (untuned `C=1.0` + engineered features) | `0.7016 ± 0.0237` | `0.9167 ± 0.0084` | `0.6371 ± 0.0212` |
| Logistic Regression (CV-tuned `C=0.1` + engineered features) | `0.7043 ± 0.0222` | `0.9172 ± 0.0083` | `0.6380 ± 0.0211` |
| **Random Forest (CV-tuned + engineered features)** | **`0.7567 ± 0.0187`** | **`0.9297 ± 0.0067`** | **`0.6406 ± 0.0236`** |

The Dummy baseline confirms why accuracy alone is not an appropriate metric for this imbalanced classification problem. On the held-out test set, it achieves approximately **84.38% accuracy** simply by predicting every session as a non-purchase, but its **precision, recall, and F1-score for the purchase class are all 0.0000**. Its test **ROC-AUC is 0.5000** and **PR-AUC is approximately 0.1562**. The corresponding confusion matrix contains **1,545 true negatives, 0 false positives, 286 false negatives, and 0 true positives**. Both Logistic Regression and Random Forest therefore provide substantial predictive value beyond the no-skill baseline.

Adding engineered session features and tuning lifted Logistic Regression's CV PR-AUC from `0.6933` (raw features) to `0.7043`, while Random Forest added another **`+0.0524` PR-AUC** with lower fold-to-fold variance (`±0.0187` vs. `±0.0222`).

### 4.2 Untouched Holdout Test Set (`n = 1,831`, `286` purchases = `15.62%`)

| Operating Point | Model | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Log Loss | Brier Score | TP / FP / FN / TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Default (`0.50`) | Logistic Regression | `0.500` | `0.9152` | `0.6875` | `0.6529` | `0.7045` | `0.6084` | `0.8990` | `0.2490` | `0.0744` | `174 / 73 / 112 / 1472` |
| Default (`0.50`) | **Random Forest** | `0.500` | **`0.9288`** | **`0.7449`** | `0.6654` | **`0.7500`** | `0.5979` | **`0.9061`** | **`0.2341`** | **`0.0700`** | `171 / 57 / 115 / 1488` |
| OOF Best-F1 | Logistic Regression | `0.250` | `0.9152` | `0.6875` | `0.6801` | `0.6094` | **`0.7692`** | `0.8869` | `0.2490` | `0.0744` | `220 / 141 / 66 / 1404` |
| OOF Best-F1 | **Random Forest** | `0.345` | **`0.9288`** | **`0.7449`** | **`0.6870`** | `0.6350` | `0.7483` | `0.8935` | **`0.2341`** | **`0.0700`** | `214 / 123 / 72 / 1422` |
| OOF `Prec >= 0.70` | Logistic Regression | `0.486` | `0.9152` | `0.6875` | `0.6593` | **`0.7008`** | `0.6224` | `0.8995` | `0.2490` | `0.0744` | `178 / 76 / 108 / 1469` |
| OOF `Prec >= 0.70` | **Random Forest** | `0.439` | **`0.9288`** | **`0.7449`** | **`0.6750`** | `0.6937` | **`0.6573`** | `0.9011` | **`0.2341`** | **`0.0700`** | `188 / 83 / 98 / 1462` |

**1,000-Sample Test Bootstrap Comparison (at OOF Best-F1 thresholds):**

| Metric | LR Mean `[95% CI]` | RF Mean `[95% CI]` | RF − LR `[95% CI]` | `P(RF > LR)` |
|---|---|---|---|---:|
| **ROC-AUC** | `0.9149 [0.8969, 0.9308]` | **`0.9285 [0.9130, 0.9432]`** | `+0.0137 [+0.0036, +0.0231]` | **`99.6%`** |
| **PR-AUC** | `0.6883 [0.6280, 0.7456]` | **`0.7452 [0.6907, 0.7946]`** | `+0.0569 [+0.0244, +0.0891]` | **`99.8%`** |
| **F1** | `0.6790 [0.6370, 0.7194]` | `0.6866 [0.6434, 0.7281]` | `+0.0076 [-0.0118, +0.0273]` | `76.8%` |

Random Forest outperforms Logistic Regression with high statistical confidence on both **PR-AUC (`99.8%` of bootstraps)** and **ROC-AUC (`99.6%` of bootstraps)**, while producing better-calibrated probabilities (`Log Loss 0.2341` vs. `0.2490`; `Brier 0.0700` vs. `0.0744`). At the OOF Best-F1 cutoffs, both models achieve similar F1 (`0.6870` RF vs. `0.6801` LR), with RF generating `18` fewer false positives (`123` vs. `141`) and LR catching `6` more true buyers (`220` vs. `214`). Under the `~70%` precision operating point, Random Forest captures `10` more buyers (`65.7%` vs. `62.2%` recall).

### 4.3 Subgroup Slice Performance (Holdout Test Set)

| Slice | `n` | Pos Rate | Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `PageValues == 0` | `1,419` | `3.9%` | Logistic Regression | `0.7837` | `0.1058` | `0.0000` | `0.0000` | `0.0000` |
| `PageValues == 0` | `1,419` | `3.9%` | Random Forest | `0.8339` | `0.1838` | `0.0345` | `0.3333` | `0.0182` |
| `PageValues > 0` | `412` | `56.1%` | Logistic Regression | `0.7362` | `0.7598` | `0.7470` | `0.6145` | `0.9524` |
| `PageValues > 0` | `412` | `56.1%` | Random Forest | `0.7799` | `0.8197` | `0.7567` | `0.6416` | `0.9221` |
| `New Visitor` | `270` | `27.0%` | Logistic Regression | `0.9052` | `0.7791` | `0.7943` | `0.8235` | `0.7671` |
| `New Visitor` | `270` | `27.0%` | Random Forest | `0.9201` | `0.8608` | `0.8143` | `0.8507` | `0.7808` |
| `Returning Visitor` | `1,554` | `13.7%` | Logistic Regression | `0.9106` | `0.6269` | `0.6482` | `0.5597` | `0.7700` |
| `Returning Visitor` | `1,554` | `13.7%` | Random Forest | `0.9258` | `0.6802` | `0.6528` | `0.5858` | `0.7371` |
| `Month == Nov (peak)` | `477` | `25.6%` | Logistic Regression | `0.8148` | `0.6543` | `0.6824` | `0.6541` | `0.7131` |
| `Month == Nov (peak)` | `477` | `25.6%` | Random Forest | `0.8566` | `0.6893` | `0.6721` | `0.6640` | `0.6803` |
| `Other Months` | `1,354` | `12.1%` | Logistic Regression | `0.9382` | `0.7409` | `0.6786` | `0.5833` | `0.8110` |
| `Other Months` | `1,354` | `12.1%` | Random Forest | `0.9499` | `0.7819` | `0.7005` | `0.6238` | `0.7988` |

Subgroup evaluation exposed a clear blind spot: at a single global Best-F1 cutoff, **Logistic Regression catches `0 / 55` buyers (`0.0%` recall)** when `PageValues == 0`, and Random Forest catches only `1 / 55` (`1.8%`). Random Forest ranks that slice notably better (`ROC-AUC 0.8339` vs. `0.7837`; `PR-AUC 0.1838` vs. `0.1058`), meaning a lower slice-specific threshold would be needed to flag zero-`PageValues` buyers.

### 4.4 Stress Tests: Temporal Shift & `PageValues` Leakage Ablation

| Experiment | Model | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | Log Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Main Holdout (All features) | Logistic Regression | `0.250` | `0.9152` | `0.6875` | `0.6801` | `0.6094` | `0.7692` | `0.2490` |
| Main Holdout (All features) | Random Forest | `0.345` | `0.9288` | `0.7449` | `0.6870` | `0.6350` | `0.7483` | `0.2341` |
| Temporal Shift (`Feb–Oct` → `Nov–Dec`) | Logistic Regression | `0.285` | `0.8058` | `0.6466` | `0.6100` | `0.6383` | `0.5840` | `0.4304` |
| Temporal Shift (`Feb–Oct` → `Nov–Dec`) | Random Forest | `0.305` | `0.8427` | `0.6712` | `0.5991` | `0.6605` | `0.5482` | `0.3991` |
| No `PageValues` Ablation (Holdout) | Logistic Regression | `0.190` | `0.7507` | `0.3306` | `0.4035` | `0.2917` | `0.6538` | `0.3788` |
| No `PageValues` Ablation (Holdout) | Random Forest | `0.225` | `0.7722` | `0.3821` | `0.4068` | `0.3243` | `0.5455` | `0.3665` |

- **Seasonal Shift:** Training on `Feb–Oct` (`12.6%` positive) and evaluating forward in time on `Nov–Dec` (`20.8%` positive) lowers ROC-AUC by `~0.09–0.11` and degrades Log Loss (`0.2341 → 0.3991` for RF), showing that holiday conversion surges require recalibration rather than relying solely on random-split CV.
- **Leakage Check:** Removing `PageValues` reduces PR-AUC by roughly half (`0.7449 → 0.3821` for RF; `0.6875 → 0.3306` for LR), confirming that most predictive signal comes from `PageValues`.

---

## 5. Diagnostic Plots

- [`figures/07_cv_and_features.png`](figures/07_cv_and_features.png) — 5-fold CV PR-AUC spread, Logistic Regression coefficients, and Random Forest feature importances.
- [`figures/08_roc_pr_curves.png`](figures/08_roc_pr_curves.png) — Holdout ROC and Precision-Recall curves with baseline and `0.70` precision reference.
- [`figures/09_confusion_matrices.png`](figures/09_confusion_matrices.png) — Holdout confusion matrices at OOF Best-F1 cutoffs.
- [`figures/10_calibration_thresholds.png`](figures/10_calibration_thresholds.png) — Calibration reliability curves, predicted probability distributions, and F1 vs. threshold curves.
- [`figures/11_slices_and_ablations.png`](figures/11_slices_and_ablations.png) — PR-AUC across subgroup slices, temporal shift, and the no-`PageValues` ablation.

---

## 6. Conclusions

1. **Random Forest (`models/random_forest_pipeline.joblib`) is the stronger model:** It outperforms Logistic Regression on PR-AUC (`0.7449` vs. `0.6875`, `99.8%` bootstrap certainty), ROC-AUC (`0.9288` vs. `0.9152`), and probability calibration (`Brier 0.0700` vs. `0.0744`) while keeping preprocessing self-contained and leakage-free.
2. **Threshold selection matters as much as model selection:** Moving from the default `0.50` cutoff to validation-tuned thresholds raises recall substantially (`0.5979 → 0.7483` for RF at `t=0.345`; `0.6084 → 0.7692` for LR at `t=0.250`), or preserves `~70%` precision at `t=0.439` (`65.7%` recall for RF).
3. **Production caveats:** Live deployment must confirm whether `PageValues` is available before session completion (otherwise behavioral-only performance is `0.3821` PR-AUC) and recalibrate thresholds/probabilities ahead of peak shopping months (`Nov–Dec`).


---

## 7. References

1. UCI Machine Learning Repository. **Online Shoppers Purchasing Intention Dataset**. Dataset used for the classification task in this project.

2. Pedregosa, F., et al. (2011). **Scikit-learn: Machine Learning in Python**. *Journal of Machine Learning Research*, 12, 2825–2830.

3. Scikit-learn Documentation. **LogisticRegression, RandomForestClassifier, DummyClassifier, GridSearchCV, RandomizedSearchCV, classification metrics, model selection and preprocessing pipelines**.

4. McKinney, W. (2010). **Data Structures for Statistical Computing in Python**. Proceedings of the 9th Python in Science Conference.

5. Harris, C. R., et al. (2020). **Array programming with NumPy**. *Nature*, 585, 357–362.