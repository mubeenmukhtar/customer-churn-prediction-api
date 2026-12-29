"""Shared feature engineering and preprocessing pipeline.

Using a single scikit-learn Pipeline/Transformer for both training and live
API inference guarantees zero train/serve skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

RAW_NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

ENGINEERED_NUMERIC_FEATURES = [
    "avg_monthly_spend",
    "charge_increase_ratio",
    "service_count",
    "is_new_month_to_month",
    "has_autopay",
]

ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

RAW_CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_RAW_FEATURES = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-specific customer churn features to a raw DataFrame."""

    def fit(self, X: pd.DataFrame, y=None) -> "ChurnFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Coerce numeric columns while preserving NaN for downstream median imputation
        for col in RAW_NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        tenure = df["tenure"].to_numpy(dtype=float)
        monthly = df["MonthlyCharges"].to_numpy(dtype=float)
        total = df["TotalCharges"].to_numpy(dtype=float)

        # 1. Average historical monthly spend (bounded to [0, 500] to prevent outlier explosions)
        safe_tenure = np.where(tenure > 0, tenure, 1.0)
        avg_spend = np.where(
            (tenure > 0) & (total > 0),
            total / safe_tenure,
            monthly,
        )
        avg_spend = np.where(np.isfinite(avg_spend), np.clip(avg_spend, 0.0, 500.0), np.nan)
        df["avg_monthly_spend"] = avg_spend

        # 2. Clipped ratio of current monthly bill to historical average (prevents outlier explosion)
        valid_ratio = np.isfinite(monthly) & np.isfinite(avg_spend) & (avg_spend > 0)
        safe_avg = np.where(valid_ratio, np.maximum(avg_spend, 1.0), 1.0)
        df["charge_increase_ratio"] = np.where(
            valid_ratio,
            np.clip(monthly / safe_avg, 0.25, 4.0),
            np.nan,
        )

        # 3. Total number of active add-on services (bundle stickiness)
        df["service_count"] = (df[ADDON_SERVICE_COLS] == "Yes").sum(axis=1).astype(int)

        # 4. High-risk segment flag: brand-new customer on a month-to-month contract
        df["is_new_month_to_month"] = (
            (df["tenure"].fillna(999) <= 6) & (df["Contract"] == "Month-to-month")
        ).astype(int)

        # 5. Automatic payment flag (customers on auto-pay churn less)
        df["has_autopay"] = (
            df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False)
        ).astype(int)

        return df


def build_preprocessing_pipeline() -> Pipeline:
    """Build the full feature engineering + encoding/scaling pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_FEATURES),
            ("cat", categorical_transformer, RAW_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineer", ChurnFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
