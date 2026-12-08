"""Data ingestion, exploratory checks, and leak-free train/test splitting."""

from typing import List, Tuple

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import OPENML_DATASET_ID, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def load_raw_data(dataset_id: int = OPENML_DATASET_ID) -> pd.DataFrame:
    """Fetch dataset from OpenML as a single pandas DataFrame."""
    bunch = fetch_openml(data_id=dataset_id, as_frame=True, parser="auto")
    df: pd.DataFrame = bunch.frame.copy()

    # Cast pandas 'category' columns to 'object' so SimpleImputer(strategy="most_frequent")
    # and OneHotEncoder handle unseen or missing categories without dtype errors.
    cat_dtype_cols = df.select_dtypes(include=["category"]).columns.tolist()
    for col in cat_dtype_cols:
        df[col] = df[col].astype("object")

    return df


def run_eda_checks(df: pd.DataFrame, target_col: str) -> None:
    """Print essential exploratory data analysis diagnostics."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS (EDA) SUMMARY")
    print("=" * 60)
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")

    print("Column Dtypes:")
    print(df.dtypes.to_string())
    print()

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print("Missing Values per Column:")
    if missing.empty:
        print("  None")
    else:
        for col, count in missing.items():
            pct = (count / len(df)) * 100
            print(f"  {col}: {count:,} ({pct:.2f}%)")
    print()

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    print(f"Categorical / Object Columns ({len(cat_cols)}): {cat_cols}")
    for col in cat_cols:
        if col != target_col:
            print(f"  {col} unique values: {df[col].dropna().unique().tolist()}")

    target_skew = float(df[target_col].skew())
    print(f"\nTarget Column ('{target_col}') Skewness: {target_skew:.4f}")
    print(f"Target Summary Stats:\n{df[target_col].describe().to_string()}")
    print("=" * 60 + "\n")


def prepare_datasets(
    dataset_id: int = OPENML_DATASET_ID,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], List[str]]:
    """Load data, run EDA, and perform train/test split before any preprocessing."""
    df = load_raw_data(dataset_id=dataset_id)

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in dataset columns: {df.columns.tolist()}"
        )

    run_eda_checks(df, target_col=target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(float)

    # Perform train/test split FIRST to guarantee zero data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    # Automatically separate numerical and categorical feature columns from X_train
    num_cols: List[str] = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols: List[str] = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    print(f"Train set shape: {X_train.shape} | Test set shape: {X_test.shape}")
    print(f"Numeric features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}\n")

    return X_train, X_test, y_train, y_test, num_cols, cat_cols


if __name__ == "__main__":
    prepare_datasets()