import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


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
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe

    best_name = max(cv_summary, key=lambda k: cv_summary[k]["f1"])
    best_pipe = fitted_pipes[best_name]

    joblib.dump(best_pipe, out_dir / "model.joblib")

    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_df.to_csv(out_dir / "test_split.csv", index=False)

    summary = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_model": best_name,
        "cv_5fold_mean": cv_summary,
    }
    (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
