import argparse
import json
from pathlib import Path
import joblib
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a single patient row (research baseline).")
    parser.add_argument("--input-csv", default="outputs/test_split.csv")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.35)
    args = parser.parse_args()

    model = joblib.load(Path("outputs/model.joblib"))
    df = pd.read_csv(args.input_csv)
    X = df.drop(columns=["target"], errors="ignore").iloc[[args.row]]
    prob = float(model.predict_proba(X)[0, 1])

    result = {
        "row": args.row,
        "prob_heart_disease": round(prob, 4),
        "threshold": args.threshold,
        "predicted_class": int(prob >= args.threshold),
        "disclaimer": "Local research baseline only; not for clinical diagnosis.",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
