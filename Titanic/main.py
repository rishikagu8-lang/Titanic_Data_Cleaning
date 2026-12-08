"""CLI runner for Assignments 1-3 and Mini Project 1 (Titanic Data Cleaning)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_cleaning import (
    encode_categorical_features,
    handle_missing_data,
    load_and_summarize,
    run_pipeline,
)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run Titanic Survival Prediction - Data Cleaning Project"
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=project_root / "data" / "titanic_raw.csv",
        help="Path to raw Kaggle Titanic CSV dataset",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=project_root / "data" / "titanic_cleaned.csv",
        help="Path to save the cleaned CSV dataset",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=project_root / "outputs",
        help="Directory to save generated plots",
    )
    parser.add_argument(
        "--age-strategy",
        choices=["median", "mean"],
        default="median",
        help="Imputation strategy for missing Age values (default: median)",
    )
    args = parser.parse_args()

    print("=== Assignment 1: Load Dataset & Summarize Stats (.info(), .describe()) ===")
    raw_df, summary = load_and_summarize(args.raw)
    print(f"Dataset shape: {summary['shape']} | Duplicate rows: {summary['duplicate_rows']}")
    print("\n--- df.info() ---")
    print(summary["info"])
    print("--- df.describe() ---")
    print(summary["describe_numeric"].round(3))
    print("\n--- Missing Values Summary ---")
    print(summary["missing_summary"])

    print("\n=== Assignment 2: Missing Data Imputation (Mean vs Median) ===")
    _, mean_report = handle_missing_data(raw_df, age_strategy="mean")
    imputed_df, median_report = handle_missing_data(raw_df, age_strategy="median")
    print(f"Mean Age fill value   : {mean_report['age_fill_value']}")
    print(f"Median Age fill value : {median_report['age_fill_value']}")
    print(f"Embarked mode fill    : {median_report['embarked_mode_value']}")
    print(f"Remaining nulls       : {median_report['remaining_nulls']}")

    print("\n=== Assignment 3: Categorical Encoding (LabelEncoder & OneHotEncoder) ===")
    encoded_df, encoders = encode_categorical_features(imputed_df)
    print(f"Sex LabelEncoder mapping : {encoders['sex_mapping']}")
    print(f"Embarked OneHot columns  : {encoders['embarked_columns']}")
    print(encoded_df[["Sex", "Sex_Encoded", "Embarked", *encoders["embarked_columns"]]].head())

    print("\n=== Mini Project 1: Export Cleaned CSV & Age Visualizations ===")
    result = run_pipeline(
        raw_csv_path=args.raw,
        cleaned_csv_path=args.out,
        outputs_dir=args.plots_dir,
        age_strategy=args.age_strategy,
    )
    print(f"Raw shape     : {result['raw_shape']}")
    print(f"Cleaned shape : {result['cleaned_shape']}")
    print(f"Saved CSV     : {result['cleaned_csv_path']}")
    for plot_path in result["plot_paths"]:
        print(f"Saved plot    : {plot_path}")


if __name__ == "__main__":
    main()
