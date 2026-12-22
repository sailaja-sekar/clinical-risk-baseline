from pathlib import Path
import pandas as pd

REQUIRED_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]


def validate_cleveland(csv_path: Path) -> None:
    df = pd.read_csv(csv_path, names=REQUIRED_COLS, na_values="?")
    if df.empty:
        raise ValueError("Dataset is empty.")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    valid_targets = {0, 1, 2, 3, 4}
    bad_targets = set(df["num"].dropna().astype(int).unique()) - valid_targets
    if bad_targets:
        raise ValueError(f"Unexpected target values: {bad_targets}")
    print(f"Validated {len(df)} rows and {len(REQUIRED_COLS)} columns.")


if __name__ == "__main__":
    validate_cleveland(Path("data/cleveland.csv"))
