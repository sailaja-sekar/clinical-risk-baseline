import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def main() -> None:
    out_dir = Path("outputs")
    model = joblib.load(out_dir / "model.joblib")
    test_df = pd.read_csv(out_dir / "test_split.csv")

    artifact_path = out_dir / "model_artifact.json"
    cv_threshold = 0.35
    threshold_source = "fallback_default"
    if artifact_path.exists():
        artifact = json.loads(artifact_path.read_text())
        if "cv_threshold" in artifact:
            cv_threshold = float(artifact["cv_threshold"])
            threshold_source = "outputs/model_artifact.json"

    y_true = test_df["target"].to_numpy()
    X_test = test_df.drop(columns=["target"])

    probs = model.predict_proba(X_test)[:, 1]
    roc_auc = round(float(roc_auc_score(y_true, probs)), 4)

    thresholds_to_eval = sorted({0.5, round(cv_threshold, 4)})
    thresholds = {}
    for thr in thresholds_to_eval:
        preds = (probs >= thr).astype(int)
        cm = confusion_matrix(y_true, preds).tolist()
        thresholds[str(thr)] = {
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "confusion_matrix_tn_fp_fn_tp": cm,
        }

    preds_default = (probs >= 0.5).astype(int)
    errors = test_df.copy()
    errors["prob_1"] = np.round(probs, 4)
    errors["pred_05"] = preds_default
    errors = errors[errors["target"] != errors["pred_05"]]

    report = {
        "test_rows": int(len(test_df)),
        "test_roc_auc": roc_auc,
        "cv_threshold": cv_threshold,
        "threshold_source": threshold_source,
        "thresholds": thresholds,
        "error_count_at_0.5": int(len(errors)),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    print("\nSample misclassifications at threshold 0.5 (up to 8):")
    cols = ["age", "sex", "cp", "thalach", "oldpeak", "ca", "thal", "target", "prob_1"]
    print(errors[cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
