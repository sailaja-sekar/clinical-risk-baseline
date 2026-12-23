import argparse
import json
from pathlib import Path
import joblib
import pandas as pd


def load_default_threshold(artifact_path: Path = Path("outputs/model_artifact.json")) -> tuple[float, str]:
    if artifact_path.exists():
        data = json.loads(artifact_path.read_text())
        if "cv_threshold" in data:
            return float(data["cv_threshold"]), "cv_oof_artifact"
    return 0.35, "fallback_default"


def main() -> None:
    default_thr, thr_source = load_default_threshold()

    parser = argparse.ArgumentParser(description="Score a single patient row (research baseline).")
    parser.add_argument("--input-csv", default="outputs/test_split.csv")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    threshold = default_thr if args.threshold is None else args.threshold
    source = thr_source if args.threshold is None else "cli_override"

    model = joblib.load(Path("outputs/model.joblib"))
    df = pd.read_csv(args.input_csv)
    X = df.drop(columns=["target"], errors="ignore").iloc[[args.row]]
    prob = float(model.predict_proba(X)[0, 1])

    result = {
        "row": args.row,
        "prob_heart_disease": round(prob, 4),
        "threshold": threshold,
        "threshold_source": source,
        "predicted_class": int(prob >= threshold),
        "disclaimer": "Local research baseline only; not for clinical diagnosis.",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
