"""
preprocessing.py
================
Feature engineering and data preparation pipeline for the
Automation Projects ROI Prediction model.
"""

import pandas as pd
import numpy as np
from datetime import datetime


# ── Constants ──────────────────────────────────────────────────────────────────

TARGET = "roi_percent"

NUMERIC_FEATURES = [
    "robots_deployed",
    "budget_usd",
    "annual_savings_usd",
    "employee_hours_saved",
    "duration_days",
    "savings_per_robot",
    "budget_per_robot",
    "hours_saved_per_robot",
    "savings_to_budget_ratio",
    "start_year",
    "start_month",
    "start_quarter",
]

CATEGORICAL_FEATURES = [
    "automation_type",
    "department",
    "industry",
    "country",
    "implementation_partner",
    "project_status",
    "ai_enabled",
    "cloud_deployment",
]

REFERENCE_DATE = datetime(2025, 1, 1)


# ── Core preprocessing ─────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV and return a copy."""
    df = pd.read_csv(path)
    return df.copy()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse dates, derive engineered features, and clean columns.
    Returns a new DataFrame — does not mutate input.
    """
    df = df.copy()

    # ── Date parsing ──────────────────────────────────────────────────────────
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["completion_date"] = pd.to_datetime(df["completion_date"], errors="coerce")

    # Project duration (days). Active/Planned projects get duration to reference date.
    df["duration_days"] = np.where(
        df["completion_date"].notna(),
        (df["completion_date"] - df["start_date"]).dt.days,
        (REFERENCE_DATE - df["start_date"]).dt.days,
    )
    df["duration_days"] = df["duration_days"].clip(lower=1)

    # Temporal features
    df["start_year"]    = df["start_date"].dt.year
    df["start_month"]   = df["start_date"].dt.month
    df["start_quarter"] = df["start_date"].dt.quarter

    # ── Ratio features ────────────────────────────────────────────────────────
    df["savings_per_robot"]       = df["annual_savings_usd"] / df["robots_deployed"].clip(lower=1)
    df["budget_per_robot"]        = df["budget_usd"]         / df["robots_deployed"].clip(lower=1)
    df["hours_saved_per_robot"]   = df["employee_hours_saved"] / df["robots_deployed"].clip(lower=1)
    df["savings_to_budget_ratio"] = df["annual_savings_usd"] / df["budget_usd"].clip(lower=1)

    # ── Binary encoding ───────────────────────────────────────────────────────
    df["ai_enabled"]       = (df["ai_enabled"]       == "Yes").astype(int)
    df["cloud_deployment"] = (df["cloud_deployment"] == "Yes").astype(int)

    return df


def get_feature_matrix(df: pd.DataFrame, encode: bool = True):
    """
    Returns (X, y) ready for sklearn.

    Parameters
    ----------
    df      : engineered DataFrame (output of engineer_features)
    encode  : if True, one-hot-encode categorical columns
    """
    df = df.copy()
    y = df[TARGET].values

    cat_cols = [c for c in CATEGORICAL_FEATURES if c not in ("ai_enabled", "cloud_deployment")]
    num_cols = NUMERIC_FEATURES + ["ai_enabled", "cloud_deployment"]

    X = df[num_cols + cat_cols].copy()

    if encode:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=False, dtype=int)

    return X, y


def split_by_status(df: pd.DataFrame):
    """
    Separate Completed/Planned projects (labelled ROI) from Active ones.
    Active projects have ROI that can be predicted but are not used for training.
    Returns (df_train, df_predict).
    """
    df_train   = df[df["project_status"] != "Active"].copy()
    df_predict = df[df["project_status"] == "Active"].copy()
    return df_train, df_predict


def get_high_roi_threshold(df: pd.DataFrame, quantile: float = 0.75) -> float:
    return df[TARGET].quantile(quantile)
