"""
feature_engineering.py
------------------------
Turns cleaned data into model-ready features, following the same logic as
the EDA notebook (tenure from signup_date, signup_year/month, categorical
encoding) but made production-safe:

- pd.get_dummies() in a notebook is fine for one-off exploration, but at
  inference time (predict.py) it can produce a different set of columns
  than what the model was trained on (e.g. a city that wasn't in the
  training data). So here we use sklearn's OneHotEncoder, fit once during
  training and saved to disk, so inference always produces the exact same
  columns in the exact same order.
- The reference date used for tenure_days (max signup_date at training
  time) is also saved, so a single new customer at inference time gets a
  consistent tenure calculation instead of comparing against itself.

Usage:
    from src.feature_engineering import build_features, get_train_test_split

    df_features = build_features(df_clean, fit=True)   # training
    df_features = build_features(new_df, fit=False)    # inference
"""

import pandas as pd
import os
import json
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


MODELS_DIR = "../Models"
ENCODER_PATH = os.path.join(MODELS_DIR, "onehot_encoder.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
REFERENCE_DATE_PATH = os.path.join(MODELS_DIR, "reference_date.json")

CATEGORICAL_COLS = [
    "gender",
    "city",
    "education_level",
    "employment_status",
    "contract_type",
]

NUMERIC_COLS = [
    "age",
    "monthly_income",
    "monthly_bill",
    "internet_usage_gb",
    "call_minutes",
    "support_tickets",
    "tenure_days",
    "signup_year",
    "signup_month",
]


def add_date_features(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """
    Create tenure_days, signup_year, signup_month from signup_date,
    then drop signup_date. Mirrors the EDA notebook exactly, but the
    reference date is saved/reused so a single new row can be scored
    consistently at inference time.
    """
    df = df.copy()

    if fit:
        reference_date = df["signup_date"].max()
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(REFERENCE_DATE_PATH, "w") as f:
            json.dump({"reference_date": reference_date.isoformat()}, f)
        print(f"[feature_engineering] Saved reference date: {reference_date}")
    else:
        with open(REFERENCE_DATE_PATH, "r") as f:
            reference_date = pd.Timestamp(json.load(f)["reference_date"])

    df["tenure_days"] = (reference_date - df["signup_date"]).dt.days
    df["signup_year"] = df["signup_date"].dt.year
    df["signup_month"] = df["signup_date"].dt.month
    df = df.drop(columns=["signup_date"])

    return df


def encode_categoricals(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """One-hot encode categorical columns using a saved/reused OneHotEncoder."""
    df = df.copy()
    cols_present = [c for c in CATEGORICAL_COLS if c in df.columns]

    if fit:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded = encoder.fit_transform(df[cols_present])
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(encoder, ENCODER_PATH)
        print(f"[feature_engineering] Fitted and saved OneHotEncoder to {ENCODER_PATH}")
    else:
        encoder = joblib.load(ENCODER_PATH)
        encoded = encoder.transform(df[cols_present])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cols_present),
        index=df.index,
    )

    df = df.drop(columns=cols_present)
    df = pd.concat([df, encoded_df], axis=1)
    return df


def scale_numeric(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """Scale numeric columns with StandardScaler, saving/loading the scaler."""
    df = df.copy()
    cols_present = [c for c in NUMERIC_COLS if c in df.columns]

    if fit:
        scaler = StandardScaler()
        df[cols_present] = scaler.fit_transform(df[cols_present])
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        print(f"[feature_engineering] Fitted and saved scaler to {SCALER_PATH}")
    else:
        scaler = joblib.load(SCALER_PATH)
        df[cols_present] = scaler.transform(df[cols_present])

    return df


def build_features(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """Full feature pipeline: date features -> one-hot encoding -> scaling."""
    df = add_date_features(df, fit=fit)
    df = encode_categoricals(df, fit=fit)
    df = scale_numeric(df, fit=fit)
    return df


def get_train_test_split(df: pd.DataFrame, target_col: str = "churn", test_size: float = 0.2, random_state: int = 42):
    """Split features/target into train and test sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[feature_engineering] Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    from data_preprocessing import load_raw_data, clean_data

    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    df_features = build_features(df_clean, fit=True)
    X_train, X_test, y_train, y_test = get_train_test_split(df_features)