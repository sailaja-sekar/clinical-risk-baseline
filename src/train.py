import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def select_oof_threshold(
    y_true: np.ndarray, oof_probs: np.ndarray, min_recall: float = 0.90
) -> dict:
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    candidates = []

    for t in thresholds:
        preds = (oof_probs >= t).astype(int)
        candidates.append({
            "threshold": float(t),
            "recall": float(recall_score(y_true, preds, zero_division=0)),
            "precision": float(precision_score(y_true, preds, zero_division=0)),
            "f1": float(f1_score(y_true, preds, zero_division=0)),
        })

    eligible = [c for c in candidates if c["recall"] >= min_recall]
    if eligible:
        best = max(eligible, key=lambda c: (c["f1"], c["recall"], -abs(c["threshold"] - 0.5)))
        rule_used = f"max_f1_recall_ge_{min_recall:.2f}_on_oof"
    else:
        best = max(candidates, key=lambda c: (c["recall"], c["f1"]))
        rule_used = "fallback_max_recall_then_f1_on_oof"

    return {
        "rule": rule_used,
        "min_recall_target": min_recall,
        "selected_threshold": round(best["threshold"], 2),
        "oof_recall": round(best["recall"], 4),
        "oof_precision": round(best["precision"], 4),
        "oof_f1": round(best["f1"], 4),
    }


def main() -> None:
    data_path = Path("data/cleveland.csv")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, names=COLS, na_values="?")
    y = (df["num"] > 0).astype(int)
    X = df.drop(columns=["num"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                CATEGORICAL_COLS,
            ),
        ]
    )

    models = {
        "logreg": LogisticRegression(max_iter=1000, random_state=42),
        "rf": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=5, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_summary = {}
    fitted_pipes = {}
    oof_by_model = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "recall", "precision"],
        )
        cv_summary[name] = {
            metric: round(float(np.mean(scores[f"test_{metric}"])), 4)
            for metric in ["f1", "roc_auc", "recall", "precision"]
        }

        oof_probs = cross_val_predict(
            clone(pipe),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
        )[:, 1]
        oof_by_model[name] = oof_probs

        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe

    best_name = max(cv_summary, key=lambda k: cv_summary[k]["f1"])
    best_pipe = fitted_pipes[best_name]
    threshold_info = select_oof_threshold(
        y_train.to_numpy(), oof_by_model[best_name], min_recall=0.90
    )

    joblib.dump(best_pipe, out_dir / "model.joblib")

    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_df.to_csv(out_dir / "test_split.csv", index=False)

    artifact_meta = {
        "model_path": "outputs/model.joblib",
        "selected_model": best_name,
        "cv_threshold": threshold_info["selected_threshold"],
        "threshold_selection": threshold_info,
    }
    (out_dir / "model_artifact.json").write_text(json.dumps(artifact_meta, indent=2))

    summary = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_model": best_name,
        "cv_threshold": threshold_info["selected_threshold"],
        "threshold_selection": threshold_info,
        "cv_5fold_mean": cv_summary,
    }
    (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
