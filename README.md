# Clinical Heart-Disease Risk Baseline

## Problem & Dataset
Binary classification of heart disease on the UCI Cleveland dataset: 303 rows, 13 features, target `num > 0` (139 with disease, 164 without). Research baseline only; not for clinical diagnosis.

## Preprocessing & Leakage Prevention
- The stratified 80/20 train/test split (`242` train / `61` test) is created before any preprocessing is fit.
- Preprocessing is part of the `scikit-learn` pipeline (`ColumnTransformer`): median imputation and scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns. In each CV fold, it is fit only on that fold's training rows.
- `src/validate.py` checks the dataset schema, row/column counts, and target values.

## Model Selection
Models were compared with 5-fold stratified CV (`random_state=42`) on the 242-row training split. The 61-row test split was not used for model selection or threshold tuning.

| Model | Settings | CV F1 | CV ROC-AUC | CV recall | CV precision |
|---|---|---|---|---|---|
| Logistic Regression (`logreg`) | `max_iter=1000`, `random_state=42` | 0.8245 | 0.9025 | 0.7834 | 0.8768 |
| Random Forest (`rf`) | `n_estimators=200`, `max_depth=6`, `min_samples_leaf=5`, `random_state=42` | 0.7847 | 0.9005 | 0.7644 | 0.8185 |

`logreg` was selected on 5-fold CV F1. Values are averages across the five folds at the default `0.50` threshold.

## Threshold Choice (Out-of-Fold CV)
Before evaluating the held-out test set, the decision threshold was selected on **training out-of-fold (OOF) predicted probabilities** (`cross_val_predict`) across candidate thresholds from **0.05 to 0.95 in increments of 0.01**.

- Pre-specified rule: select the threshold with the highest F1 while maintaining recall >= 0.90.
- Fallback rule: if no candidate threshold achieves recall >= 0.90, select the threshold with the highest recall, using F1 as the tie-breaker.
- Selected threshold: **0.27** (`max_f1_recall_ge_0.90_on_oof`)
- Training OOF metrics at `0.27`: recall `0.9009`, precision `0.6993`, F1 `0.7874`
- Persisted in `outputs/model_artifact.json` (selected threshold and selection method) and loaded by default in `app.py` (still overridable via `--threshold`).

## Test Results (`logreg`)
Evaluated once on the held-out 61-row test split (33 without disease, 28 with). Confusion matrices are `[[TN, FP], [FN, TP]]`.

Test ROC-AUC: `0.9665` (threshold-independent)

| Threshold | Recall | Precision | F1 | Confusion matrix | Misclassified |
|---|---|---|---|---|---|
| 0.50 | 0.9286 (26/28) | 0.8387 (26/31) | 0.8814 | [[28, 5], [2, 26]] | 7 |
| 0.27 | 0.9643 (27/28) | 0.7297 (27/37) | 0.8308 | [[23, 10], [1, 27]] | 11 |

Neither threshold is universally superior: `0.27` is the pre-specified high-recall screening operating point (catching 1 additional positive case vs. `0.50`, at the cost of 5 additional false positives), while `0.50` achieves higher precision, F1, and fewer total misclassifications on this test split.

## Caveats
- The test split has only 28 positive cases. One missed case changes recall by about 3.6 percentage points. The approximate 95% Wilson interval for recall of 27/28 is 0.82 to 0.99.
- Results come from one train/test split with one random seed (`random_state=42`) and have not been externally validated.
- Missing values appear in `ca` (4 of 303 rows) and `thal` (2 of 303 rows); they are imputed inside the pipeline.
- Not validated for clinical diagnosis or decision support.

## Usage
Install dependencies:
```powershell
pip install -r requirements.txt