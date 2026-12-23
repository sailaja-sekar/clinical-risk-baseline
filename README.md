# Clinical Heart-Disease Risk Baseline

## Problem & Dataset
Binary classification of heart disease on the UCI Cleveland dataset: 303 rows, 13 features, target `num > 0` (139 with disease, 164 without). Research baseline only; not for clinical diagnosis.

## Preprocessing & Leakage Prevention
- The stratified 80/20 train/test split is made before any preprocessing is fit.
- Preprocessing is part of the model pipeline: median imputation and scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns. In each CV fold, it is fit only on that fold's training rows.
- `src/validate.py` checks the schema and target values.

## Model Selection
Models were compared with 5-fold stratified CV on the 242-row training split. The 61-row test split was not used for model selection.

| Model | Settings | CV F1 | CV ROC-AUC | CV recall | CV precision |
|---|---|---|---|---|---|
| Logistic Regression (`logreg`) | `max_iter=1000` | 0.8245 | 0.9025 | 0.7834 | 0.8768 |
| Random Forest (`rf`) | `n_estimators=200`, `max_depth=6`, `min_samples_leaf=5` | 0.7847 | 0.9005 | 0.7644 | 0.8185 |

`logreg` was selected on CV F1. Values are averages across the five folds at the default 0.5 threshold.

## Test Results (`logreg`)
The test split has 61 rows: 33 without disease and 28 with. Confusion matrices are `[[TN, FP], [FN, TP]]`.

Test ROC-AUC: 0.9665 (threshold-independent)

| Threshold | Recall | Precision | F1 | Confusion matrix | Misclassified |
|---|---|---|---|---|---|
| 0.50 | 0.9286 (26/28) | 0.8387 (26/31) | 0.8814 | [[28, 5], [2, 26]] | 7 |
| 0.35 | 0.9643 (27/28) | 0.8182 (27/33) | 0.8852 | [[27, 6], [1, 27]] | 7 |

## Threshold Choice
The 0.35 threshold was chosen after viewing test-set results, so the test recall figures are exploratory, not a clean held-out estimate.

## Caveats
- The test split has only 28 positive cases. One missed case changes recall by about 3.6 points. The approximate 95% Wilson interval for recall of 27/28 is 0.82 to 0.99.
- Results come from one train/test split with one random seed (`random_state=42`). They have not been tested on other data.
  Missing values appear in ca (4 of 303 rows) and thal (2 of 303 rows). They are imputed inside the pipeline.
- Not validated for clinical use.

## Usage
Install dependencies:
```powershell
pip install -r requirements.txt
```
Train and evaluate:
```powershell
python src/train.py
```
Validate the data:
```powershell
python src/validate.py
```
Score one row at the 0.35 threshold:
```powershell
python app.py --row 0 --threshold 0.35
```
