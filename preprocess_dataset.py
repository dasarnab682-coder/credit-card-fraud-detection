"""Clean and preprocess the credit card fraud dataset for modeling.

Outputs:
- creditcard_cleaned.csv: Deduplicated, type-validated, chronologically sorted dataset.
- processed_data/train.csv: Stratified 80% split with engineered & train-fitted scaled features.
- processed_data/test.csv: Stratified 20% split transformed using the train-fitted scaler.
- processed_data/preprocessor.joblib: Fitted scikit-learn ColumnTransformer (no custom classes).
- processed_data/metadata.json: Cleaning, split, and schema summary report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

V_FEATURES = [f"V{i}" for i in range(1, 29)]
EXPECTED_COLUMNS = ["Time", *V_FEATURES, "Amount", "Class"]
SCALED_FEATURES = [*V_FEATURES, "Log_Amount"]
PASSTHROUGH_FEATURES = ["Is_Zero_Amount", "Hour_Sin", "Hour_Cos"]
MODEL_FEATURES = [*SCALED_FEATURES, *PASSTHROUGH_FEATURES]


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate schema/types, remove invalid rows and exact duplicates, and sort by Time."""
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    cleaned = df[EXPECTED_COLUMNS].copy()
    raw_rows = len(cleaned)

    # Coerce all columns to numeric and drop rows with NaN or Inf values.
    for col in EXPECTED_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    nan_rows = int(cleaned.isna().any(axis=1).sum())
    if nan_rows > 0:
        cleaned = cleaned.dropna()

    numeric_vals = cleaned[EXPECTED_COLUMNS].to_numpy(dtype=np.float64)
    inf_mask = ~np.isfinite(numeric_vals).all(axis=1)
    inf_rows = int(inf_mask.sum())
    if inf_rows > 0:
        cleaned = cleaned.loc[~inf_mask]

    # Enforce valid domain constraints on Class, Time, and Amount.
    invalid_class = int((~cleaned["Class"].isin([0, 1])).sum())
    invalid_time = int((cleaned["Time"] < 0).sum())
    invalid_amount = int((cleaned["Amount"] < 0).sum())

    valid_mask = (
        cleaned["Class"].isin([0, 1])
        & (cleaned["Time"] >= 0)
        & (cleaned["Amount"] >= 0)
    )
    cleaned = cleaned.loc[valid_mask].copy()
    cleaned["Class"] = cleaned["Class"].astype(np.int64)

    # Remove exact duplicate transactions to prevent train/test leakage.
    dup_mask = cleaned.duplicated(keep="first")
    duplicates_removed = int(dup_mask.sum())
    duplicates_by_class = {
        str(k): int(v)
        for k, v in cleaned.loc[dup_mask, "Class"].value_counts().to_dict().items()
    }
    cleaned = cleaned.loc[~dup_mask].copy()

    # Check that identical feature vectors do not have conflicting Class labels.
    feature_cols = ["Time", *V_FEATURES, "Amount"]
    label_conflicts = int(
        (cleaned.groupby(feature_cols, sort=False)["Class"].nunique() > 1).sum()
    )
    if label_conflicts > 0:
        raise ValueError(f"Found {label_conflicts} feature-duplicate groups with conflicting labels.")

    cleaned = cleaned.sort_values("Time", kind="mergesort").reset_index(drop=True)

    stats = {
        "raw_rows": raw_rows,
        "nan_rows_removed": nan_rows,
        "inf_rows_removed": inf_rows,
        "invalid_domain_rows_removed": invalid_class + invalid_time + invalid_amount,
        "exact_duplicates_removed": duplicates_removed,
        "exact_duplicates_removed_by_class": duplicates_by_class,
        "cleaned_rows": len(cleaned),
        "cleaned_class_counts": {
            str(k): int(v) for k, v in cleaned["Class"].value_counts().sort_index().to_dict().items()
        },
        "cleaned_fraud_rate": float(cleaned["Class"].mean()),
    }
    return cleaned, stats


def engineer_features(features: pd.DataFrame) -> pd.DataFrame:
    """Create cyclical time-of-day and log-transformed amount features without target leakage."""
    out = pd.DataFrame(index=features.index)
    for col in V_FEATURES:
        out[col] = features[col].astype(np.float64)

    hour_of_day = (features["Time"].astype(np.float64) / 3600.0) % 24.0
    angle = 2.0 * np.pi * hour_of_day / 24.0

    out["Log_Amount"] = np.log1p(features["Amount"].astype(np.float64))
    out["Is_Zero_Amount"] = (features["Amount"] == 0).astype(np.int64)
    out["Hour_Sin"] = np.sin(angle)
    out["Hour_Cos"] = np.cos(angle)
    return out[MODEL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Build a pure scikit-learn ColumnTransformer using RobustScaler for outlier-resilient scaling."""
    return ColumnTransformer(
        transformers=[
            ("robust_scaler", RobustScaler(), SCALED_FEATURES),
            ("passthrough", "passthrough", PASSTHROUGH_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def run_pipeline(
    input_path: Path,
    cleaned_path: Path,
    output_dir: Path,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """Execute cleaning, feature engineering, stratified splitting, scaling, and artifact export."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    raw_df = pd.read_csv(input_path)
    cleaned_df, clean_stats = validate_and_clean(raw_df)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    X_raw = cleaned_df.drop(columns=["Class"])
    y = cleaned_df["Class"]

    X_eng = engineer_features(X_raw)
    X_train_eng, X_test_eng, y_train, y_test = train_test_split(
        X_eng,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train_eng)
    X_test_scaled = preprocessor.transform(X_test_eng)

    feature_names = list(preprocessor.get_feature_names_out())
    train_df = pd.DataFrame(X_train_scaled, columns=feature_names)
    train_df["Is_Zero_Amount"] = train_df["Is_Zero_Amount"].astype(np.int64)
    train_df["Class"] = y_train.to_numpy(dtype=np.int64)

    test_df = pd.DataFrame(X_test_scaled, columns=feature_names)
    test_df["Is_Zero_Amount"] = test_df["Is_Zero_Amount"].astype(np.int64)
    test_df["Class"] = y_test.to_numpy(dtype=np.int64)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    preprocessor_path = output_dir / "preprocessor.joblib"
    metadata_path = output_dir / "metadata.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    joblib.dump(preprocessor, preprocessor_path)

    metadata = {
        **clean_stats,
        "test_size": test_size,
        "random_state": random_state,
        "scaler": "RobustScaler (fitted on train split only)",
        "model_features": feature_names,
        "train_rows": len(train_df),
        "train_fraud_count": int(train_df["Class"].sum()),
        "train_fraud_rate": float(train_df["Class"].mean()),
        "test_rows": len(test_df),
        "test_fraud_count": int(test_df["Class"].sum()),
        "test_fraud_rate": float(test_df["Class"].mean()),
        "outputs": {
            "cleaned_dataset": str(cleaned_path),
            "train_dataset": str(train_path),
            "test_dataset": str(test_path),
            "preprocessor": str(preprocessor_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and preprocess creditcard.csv.")
    parser.add_argument("--input", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--cleaned", type=Path, default=Path("creditcard_cleaned.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed_data"))
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    metadata = run_pipeline(
        input_path=args.input,
        cleaned_path=args.cleaned,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
