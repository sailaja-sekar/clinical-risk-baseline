# Clinical Heart-Disease Risk Baseline

Leakage-free binary classification baseline on the UCI Heart Disease Cleveland subset (`processed.cleveland.data`, 303 rows, 13 clinical features; target `num > 0`).

## Setup & Reproduce

From `clinical-risk-baseline`:

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. Place `processed.cleveland.data` at `data/cleveland.csv` (see [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease))
5. `python src/train.py`
6. `python src/evaluate.py`

## Methodology & Leakage Controls

- Binary target maps Cleveland `num` values `1-4` to `1` and `0` to `0` (164 negative, 139 positive).
- Stratified 80/20 split (`242` train / `61` test, `random_state=42`) happens before fitting any preprocessing or estimator.
- Numeric features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) use median imputation + `StandardScaler`; categorical features (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) use most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` inside a `ColumnTransformer` + `Pipeline`.
- Model selection uses 5-fold stratified CV on the training split only; the winning pipeline is persisted to `outputs/model.joblib`.

## Results

### 5-Fold Cross-Validation (Training Split, n=242)

| Model | F1 | ROC-AUC | Recall | Precision |
|---|---:|---:|---:|---:|
| Logistic Regression (selected) | 0.8245 | 0.9025 | 0.7834 | 0.8768 |
| Random Forest | 0.7847 | 0.9005 | 0.7644 | 0.8185 |

### Held-Out Test Set (n=61, ROC-AUC = 0.9665)

| Threshold | Precision | Recall | F1 | Confusion Matrix [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---|
| 0.50 | 0.8387 | 0.9286 | 0.8814 | [[28, 5], [2, 26]] |
| 0.35 | 0.8182 | 0.9643 | 0.8852 | [[27, 6], [1, 27]] |

## Limitations & Next Steps

- Small sample size (303 total, 61 test), so test metrics can shift noticeably with a different split.
- Missing `ca` (4 rows) and `thal` (2 rows) are handled with simple imputation; no calibration curve or subgroup fairness audit is included yet.
- Saved `outputs/model.joblib` is a local research artifact, not a clinical decision system or deployed API.
