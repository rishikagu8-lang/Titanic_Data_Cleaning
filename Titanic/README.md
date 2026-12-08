# Titanic Survival Prediction – Data Cleaning Project

This project completes **Assignments 1–3** and **Mini Project 1 ("Titanic Survival Prediction – Data Cleaning Project")** using Python, Pandas, Matplotlib, Seaborn, and scikit-learn.

## Project Structure

```text
titanic-data-cleaning-project/
├── data/
│   ├── titanic_raw.csv              # Kaggle Titanic dataset (891 rows x 12 columns)
│   └── titanic_cleaned.csv          # Cleaned & encoded dataset exported by the pipeline
├── notebooks/
│   └── titanic_data_cleaning.ipynb  # Executed notebook with code, plots & Markdown analysis
├── outputs/
│   ├── age_distribution_comparison.png
│   └── age_by_survival.png
├── src/
│   ├── __init__.py
│   └── data_cleaning.py             # Reusable loading, imputation, encoding & plotting helpers
├── tests/
│   └── test_data_cleaning.py        # Unit tests for summary, imputation, encoding & CSV export
├── main.py                          # CLI entrypoint for Assignments 1-3 & Mini Project 1
├── requirements.txt
└── README.md
```

## Covered Requirements

1. **Assignment 1 – Dataset Loading & Summary Statistics**
   - Loads `data/titanic_raw.csv` with Pandas and inspects `.info()`, `.describe()`, duplicate counts, and missing value frequencies.
2. **Assignment 2 – Missing Data Imputation (Mean / Median)**
   - Compares mean vs. median imputation on `Age` (177 missing values) and applies median imputation (`28.0`) along with an `Age_Missing` flag.
   - Imputes `Embarked` (2 missing values) with mode (`'S'`), extracts `Has_Cabin` and `Deck` from `Cabin` (687 missing values), and drops the raw `Cabin` column.
3. **Assignment 3 – Categorical Variable Encoding**
   - Encodes `Sex` with `LabelEncoder` (`Sex_Encoded`: `female -> 0`, `male -> 1`).
   - Encodes `Embarked` with `OneHotEncoder` (`Embarked_C`, `Embarked_Q`, `Embarked_S`) to avoid false ordinal ordering.
4. **Mini Project 1 – Titanic Data Cleaning Deliverables**
   - Cleans all missing values (`0` nulls remaining).
   - Encodes `Sex` and `Embarked`.
   - Visualizes `Age` distribution before vs. after imputation and across survival status with Matplotlib & Seaborn.
   - Outputs the cleaned dataset to `data/titanic_cleaned.csv`.

## Setup & Usage

```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Run the CLI pipeline (Assignments 1-3 + Mini Project 1)
python main.py

# Run unit tests
python -m unittest discover -s tests -v

# Launch Jupyter Notebook
jupyter notebook notebooks/titanic_data_cleaning.ipynb
```
