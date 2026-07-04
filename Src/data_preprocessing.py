"""
data_preprocessing.py
----------------------
Handles loading raw data and basic cleaning for the Telecom Customer Churn
Feature Engineering Dataset (Tassawar Abbas).

Raw columns:
    customer_id, signup_date, age, gender, city, education_level,
    employment_status, monthly_income, monthly_bill, internet_usage_gb,
    call_minutes, contract_type, support_tickets, customer_feedback, churn

This module only does cleaning — no feature creation, no encoding.
That belongs in feature_engineering.py.

Usage:
    from src.data_preprocessing import load_raw_data, clean_data

    df = load_raw_data("Data/Raw/customer_churn.csv")
    df_clean = clean_data(df)
"""

import pandas as pd
import os


RAW_DATA_PATH = os.path.join("Data", "Raw", "customer_churn.csv")
PROCESSED_DATA_PATH = os.path.join("Data", "Processed", "cleaned_churn.csv")


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw customer churn CSV file."""
    df = pd.read_csv(path)
    print(f"[data_preprocessing] Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe:
    - Drop customer_id (not predictive, just an identifier)
    - Drop customer_feedback (EDA showed churn rate stays within 35% ± 5%
      across every phrase, and positive-sounding feedback churns at nearly
      the same rate as negative-sounding feedback — the text appears to be
      randomly/synthetically assigned rather than reflecting genuine
      customer sentiment, so it carries no reliable predictive signal)
    - Parse signup_date to datetime
    - Strip whitespace from string columns
    - Drop duplicate rows
    - Handle missing values
    """
    df = df.copy()

    # Standardize column names (defensive, in case of stray spaces)
    df.columns = [c.strip() for c in df.columns]

    # Drop identifier column
    if "customer_id" in df.columns:
        df = df.drop(columns=["customer_id"])

    # Drop customer_feedback — see docstring for reasoning
    if "customer_feedback" in df.columns:
        df = df.drop(columns=["customer_feedback"])
        print("[data_preprocessing] Dropped customer_feedback (weak/no correlation with churn)")

    # Parse date column
    if "signup_date" in df.columns:
        df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")

    # Strip whitespace from object/string columns
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()

    # Drop exact duplicate rows
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    if before != after:
        print(f"[data_preprocessing] Dropped {before - after} duplicate rows")

    # Handle missing values
    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        print(f"[data_preprocessing] Found {missing_before} missing values")

        num_cols = df.select_dtypes(include=["int64", "float64"]).columns
        for col in num_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())

        cat_cols = df.select_dtypes(include="object").columns
        for col in cat_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mode()[0])

        # signup_date: if any slipped through as NaT, drop those rows
        # (imputing a fake signup date would corrupt tenure calculation)
        if "signup_date" in df.columns and df["signup_date"].isnull().any():
            dropped = df["signup_date"].isnull().sum()
            df = df.dropna(subset=["signup_date"])
            print(f"[data_preprocessing] Dropped {dropped} rows with invalid signup_date")

    print(f"[data_preprocessing] Cleaned data shape: {df.shape}")
    return df


def save_processed_data(df: pd.DataFrame, path: str = PROCESSED_DATA_PATH) -> None:
    """Save the cleaned dataframe to the processed data folder."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[data_preprocessing] Saved processed data to {path}")


if __name__ == "__main__":
    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    save_processed_data(df_clean)