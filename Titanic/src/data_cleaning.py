"""Core data cleaning, imputation, encoding, and visualization pipeline
for Assignments 1-3 and Mini Project 1 (Titanic Survival Prediction - Data Cleaning).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


def load_and_summarize(csv_path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load a CSV dataset with Pandas and collect .info(), .describe(), and missing stats."""
    df = pd.read_csv(csv_path)

    info_buffer = io.StringIO()
    df.info(buf=info_buffer)

    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_summary = pd.DataFrame(
        {
            "missing_count": missing_counts,
            "missing_pct": missing_pct,
            "dtype": df.dtypes.astype(str),
        }
    )

    summary = {
        "shape": df.shape,
        "info": info_buffer.getvalue(),
        "describe_numeric": df.describe(),
        "describe_all": df.describe(include="all"),
        "missing_summary": missing_summary,
        "duplicate_rows": int(df.duplicated().sum()),
    }
    return df, summary


def handle_missing_data(
    df: pd.DataFrame,
    age_strategy: Literal["median", "mean"] = "median",
) -> tuple[pd.DataFrame, dict]:
    """Handle missing values in the Titanic dataset using principled imputation.

    - Age (~19.9% missing): Imputed using median (default, robust to right-skew)
      or mean. Also records an `Age_Missing` indicator before imputation.
    - Embarked (~0.2% missing): Imputed using the mode (most frequent port).
    - Fare (if missing): Imputed using median fare.
    - Cabin (~77.1% missing): Too sparse for reliable value imputation; preserved
      via a binary `Has_Cabin` feature and `Deck` ('Unknown' for missing) before
      dropping the raw `Cabin` text column.
    """
    cleaned = df.copy()

    age_mean = float(cleaned["Age"].mean())
    age_median = float(cleaned["Age"].median())
    fill_age = age_median if age_strategy == "median" else age_mean

    cleaned["Age_Missing"] = cleaned["Age"].isna().astype(int)
    cleaned["Age"] = cleaned["Age"].fillna(fill_age)

    embarked_mode = str(cleaned["Embarked"].mode(dropna=True)[0])
    cleaned["Embarked"] = cleaned["Embarked"].fillna(embarked_mode)

    if cleaned["Fare"].isna().any():
        cleaned["Fare"] = cleaned["Fare"].fillna(float(cleaned["Fare"].median()))

    if "Cabin" in cleaned.columns:
        cleaned["Has_Cabin"] = cleaned["Cabin"].notna().astype(int)
        cleaned["Deck"] = (
            cleaned["Cabin"]
            .fillna("Unknown")
            .astype(str)
            .str[0]
            .where(cleaned["Cabin"].notna(), "Unknown")
        )
        cleaned = cleaned.drop(columns=["Cabin"])

    imputation_report = {
        "age_strategy": age_strategy,
        "age_mean_value": round(age_mean, 4),
        "age_median_value": round(age_median, 4),
        "age_fill_value": round(fill_age, 4),
        "embarked_mode_value": embarked_mode,
        "remaining_nulls": int(cleaned.isna().sum().sum()),
    }
    return cleaned, imputation_report


def encode_categorical_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Encode Sex using LabelEncoder and Embarked using OneHotEncoder.

    - Sex (binary: female/male): LabelEncoder maps cleanly to 0/1 in `Sex_Encoded`.
    - Embarked (nominal: C, Q, S): OneHotEncoder avoids introducing false ordinal
      ranking between embarkation ports and produces `Embarked_C`, `Embarked_Q`,
      `Embarked_S` columns.
    """
    encoded = df.copy()

    label_encoder = LabelEncoder()
    encoded["Sex_Encoded"] = label_encoder.fit_transform(encoded["Sex"].astype(str))

    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    except TypeError:
        ohe = OneHotEncoder(sparse=False, handle_unknown="ignore")

    embarked_matrix = ohe.fit_transform(encoded[["Embarked"]].astype(str))
    embarked_cols = [f"Embarked_{cat}" for cat in ohe.categories_[0]]
    embarked_df = pd.DataFrame(
        embarked_matrix.astype(int),
        columns=embarked_cols,
        index=encoded.index,
    )

    encoded = pd.concat([encoded, embarked_df], axis=1)

    encoders = {
        "sex_label_encoder": label_encoder,
        "sex_mapping": dict(
            zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))
        ),
        "embarked_onehot_encoder": ohe,
        "embarked_columns": embarked_cols,
    }
    return encoded, encoders


def visualize_age_distribution(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Create Matplotlib & Seaborn visualizations for Age distribution and cleaning."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    saved_files: list[Path] = []

    # 1. Age Distribution: Raw vs Median-Imputed (Histogram + KDE + Boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(
        raw_df["Age"].dropna(),
        bins=30,
        kde=True,
        color="#3b82f6",
        ax=axes[0],
        label="Original Age (n={})".format(raw_df["Age"].notna().sum()),
    )
    axes[0].axvline(
        raw_df["Age"].mean(),
        color="#ef4444",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean ({raw_df['Age'].mean():.2f})",
    )
    axes[0].axvline(
        raw_df["Age"].median(),
        color="#10b981",
        linestyle="-",
        linewidth=1.8,
        label=f"Median ({raw_df['Age'].median():.2f})",
    )
    axes[0].set_title("Age Distribution Before Imputation")
    axes[0].set_xlabel("Age (Years)")
    axes[0].set_ylabel("Passenger Count")
    axes[0].legend()

    sns.histplot(
        cleaned_df["Age"],
        bins=30,
        kde=True,
        color="#10b981",
        ax=axes[1],
        label=f"Cleaned Age (n={len(cleaned_df)})",
    )
    axes[1].axvline(
        cleaned_df["Age"].median(),
        color="#065f46",
        linestyle="-",
        linewidth=1.8,
        label=f"Imputed Median ({cleaned_df['Age'].median():.2f})",
    )
    axes[1].set_title("Age Distribution After Median Imputation")
    axes[1].set_xlabel("Age (Years)")
    axes[1].set_ylabel("Passenger Count")
    axes[1].legend()

    fig.suptitle(
        "Titanic Passenger Age Distribution: Before vs. After Imputation",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    age_comp_path = out_path / "age_distribution_comparison.png"
    fig.savefig(age_comp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(age_comp_path)

    # 2. Age Distribution by Survival & Sex
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_df = cleaned_df.copy()
    plot_df["Survival Status"] = plot_df["Survived"].map({0: "Did Not Survive", 1: "Survived"})

    sns.kdeplot(
        data=plot_df,
        x="Age",
        hue="Survival Status",
        fill=True,
        common_norm=False,
        alpha=0.4,
        palette={"Did Not Survive": "#ef4444", "Survived": "#10b981"},
        ax=axes[0],
    )
    axes[0].set_title("Age Density by Survival Status")
    axes[0].set_xlabel("Age (Years)")

    sns.boxplot(
        data=plot_df,
        x="Sex",
        y="Age",
        hue="Survival Status",
        palette={"Did Not Survive": "#fca5a5", "Survived": "#6ee7b7"},
        ax=axes[1],
    )
    axes[1].set_title("Age Boxplot by Sex and Survival Status")
    axes[1].set_xlabel("Sex")
    axes[1].set_ylabel("Age (Years)")

    fig.suptitle(
        "Titanic Age Distribution Across Survival Outcomes",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    age_surv_path = out_path / "age_by_survival.png"
    fig.savefig(age_surv_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(age_surv_path)

    return saved_files


def run_pipeline(
    raw_csv_path: str | Path,
    cleaned_csv_path: str | Path,
    outputs_dir: str | Path,
    age_strategy: Literal["median", "mean"] = "median",
) -> dict:
    """Execute the full Titanic data cleaning pipeline and export artifacts."""
    raw_df, summary = load_and_summarize(raw_csv_path)
    imputed_df, imputation_report = handle_missing_data(raw_df, age_strategy=age_strategy)
    cleaned_df, encoders = encode_categorical_features(imputed_df)

    cleaned_path = Path(cleaned_csv_path)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    plot_paths = visualize_age_distribution(raw_df, cleaned_df, outputs_dir)

    return {
        "raw_shape": raw_df.shape,
        "cleaned_shape": cleaned_df.shape,
        "summary": summary,
        "imputation_report": imputation_report,
        "sex_mapping": encoders["sex_mapping"],
        "embarked_columns": encoders["embarked_columns"],
        "cleaned_csv_path": cleaned_path,
        "plot_paths": plot_paths,
    }
