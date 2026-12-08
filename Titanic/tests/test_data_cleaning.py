"""Unit tests for the Titanic data cleaning pipeline."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.data_cleaning import (
    encode_categorical_features,
    handle_missing_data,
    load_and_summarize,
    run_pipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "titanic_raw.csv"


class TestTitanicDataCleaning(unittest.TestCase):
    def test_load_and_summarize(self):
        df, summary = load_and_summarize(RAW_CSV)
        self.assertEqual(df.shape[0], 891)
        self.assertIn("Age", df.columns)
        self.assertIn("Sex", df.columns)
        self.assertIn("Embarked", df.columns)
        self.assertIn("RangeIndex", summary["info"])
        self.assertIn("mean", summary["describe_numeric"].index)

    def test_handle_missing_data_median_and_mean(self):
        raw_df, _ = load_and_summarize(RAW_CSV)

        median_df, median_report = handle_missing_data(raw_df, age_strategy="median")
        self.assertEqual(median_report["remaining_nulls"], 0)
        self.assertEqual(int(median_df.isna().sum().sum()), 0)
        self.assertIn("Has_Cabin", median_df.columns)
        self.assertIn("Age_Missing", median_df.columns)
        self.assertNotIn("Cabin", median_df.columns)

        mean_df, mean_report = handle_missing_data(raw_df, age_strategy="mean")
        self.assertEqual(mean_report["remaining_nulls"], 0)
        self.assertNotEqual(
            median_report["age_fill_value"],
            mean_report["age_fill_value"],
        )
        self.assertEqual(int(mean_df["Age"].isna().sum()), 0)

    def test_encode_categorical_features(self):
        raw_df, _ = load_and_summarize(RAW_CSV)
        imputed_df, _ = handle_missing_data(raw_df, age_strategy="median")
        encoded_df, encoders = encode_categorical_features(imputed_df)

        self.assertIn("Sex_Encoded", encoded_df.columns)
        self.assertEqual(set(encoded_df["Sex_Encoded"].unique()), {0, 1})
        self.assertEqual(encoders["sex_mapping"], {"female": 0, "male": 1})

        for col in ["Embarked_C", "Embarked_Q", "Embarked_S"]:
            self.assertIn(col, encoded_df.columns)
        # Each row must have exactly one 1 across one-hot Embarked columns
        row_sums = encoded_df[["Embarked_C", "Embarked_Q", "Embarked_S"]].sum(axis=1)
        self.assertTrue((row_sums == 1).all())

    def test_end_to_end_pipeline_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_csv = tmp / "titanic_cleaned.csv"
            plots_dir = tmp / "outputs"

            result = run_pipeline(RAW_CSV, out_csv, plots_dir)

            self.assertTrue(out_csv.exists())
            cleaned = pd.read_csv(out_csv)
            self.assertEqual(cleaned.shape[0], 891)
            self.assertEqual(int(cleaned.isna().sum().sum()), 0)
            self.assertEqual(len(result["plot_paths"]), 2)
            for plot_path in result["plot_paths"]:
                self.assertTrue(plot_path.exists())
                self.assertGreater(plot_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
