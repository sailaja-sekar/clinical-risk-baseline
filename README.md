# Clinical Heart-Disease Risk Baseline

## Problem & Dataset
Binary heart-disease risk baseline on UCI Cleveland (303 rows, 13 features; target `num > 0`, stratified 80/20 split). Research baseline only; not for clinical diagnosis.

## Preprocessing & Leakage Prevention
- Stratified train/test split occurs before fitting preprocessing.
- `ColumnTransformer` fits on training data only; `src/validate.py` checks schema and target values.

## Model Selection & Comparison
- Evaluated **Logistic Regression** (`logreg`) and **Random Forest** (`rf`, `n_estimators=200`, `max_depth=6`, `min_samples_leaf=5`) using the same stratified 80/20 split (`242` train / `61` test) and 5-fold CV with `ColumnTransformer` fit inside each fold.
- Selected **`logreg`** by 5-fold CV F1 (`0.8245` vs. `0.7847` for `rf`; CV ROC-AUC `0.9025` vs. `0.9005`, CV recall `0.7834` vs. `0.7644`, CV precision `0.8768` vs. `0.8185`).

## Evaluation Metrics (Held-Out Test Set)
- **Test ROC-AUC (`n=61`):** `0.9665`
- **Threshold `0.50`:** F1 `0.8814`, recall `0.9286`, precision `0.8387`, confusion matrix `[[28, 5], [2, 26]]` (`error_count_at_0.5`: `7`)
- **Threshold `0.35`:** F1 `0.8852`, recall `0.9643`, precision `0.8182`, confusion matrix `[[27, 6], [1, 27]]`

## Threshold (`0.35`) Note
- Recall-oriented inspection threshold; not formally tuned via nested CV or test-set optimization.

## CLI Usage & Sample Output
```powershell
python src/validate.py
python app.py --row 0 --threshold 0.35
```
