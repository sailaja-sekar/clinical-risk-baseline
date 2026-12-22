# Clinical Heart-Disease Risk Baseline

## Problem & Dataset
Binary heart-disease risk baseline on UCI Cleveland (303 rows, 13 features; target `num > 0`, stratified 80/20 split). Research baseline only; not for clinical diagnosis.

## Preprocessing & Leakage Prevention
- Stratified train/test split occurs before fitting preprocessing.
- `ColumnTransformer` fits on training data only; `src/validate.py` checks schema and target values.

## Model Selection & Comparison
- Logistic Regression selected via 5-fold CV (F1: `0.8245`, ROC-AUC: `0.9025`).
- Other models (e.g., Random Forest): not yet benchmarked in this baseline.

## Evaluation Metrics (Held-Out Test Set)
- ROC-AUC: `0.9665`
- Threshold `0.50` vs `0.35`: recall `0.9286` -> `0.9643` (F1 at `0.50`: `0.8852` where logged).
- Precision / Confusion Matrix: Not logged in `outputs/metrics.json`.

## Threshold (`0.35`) Note
- Recall-oriented inspection threshold; not formally tuned via nested CV or test-set optimization.

## CLI Usage & Sample Output
```powershell
python src/validate.py
python app.py --row 0 --threshold 0.35
```
