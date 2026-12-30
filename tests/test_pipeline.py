"""Unit and ML calibration tests for data loading, feature engineering, and prediction logic."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from src.api import CustomerFeatures
from src.data_loader import load_clean_dataset
from src.features import ALL_RAW_FEATURES, ChurnFeatureEngineer
from src.predict import DEFAULT_MODEL_PATH, _assign_risk_tier


def _sample_row(**overrides) -> dict:
    row = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 100.0,
        "TotalCharges": 1200.0,
    }
    row.update(overrides)
    return row


def test_load_clean_dataset_integrity() -> None:
    df = load_clean_dataset()
    assert df.shape[0] == 7043
    assert df["TotalCharges"].isna().sum() == 0
    assert set(df["Churn"].unique()) == {0, 1}


def test_feature_engineer_preserves_nan_for_imputer() -> None:
    df = pd.DataFrame([_sample_row(MonthlyCharges=np.nan, TotalCharges=np.nan)])
    transformed = ChurnFeatureEngineer().fit_transform(df)
    assert pd.isna(transformed["MonthlyCharges"].iloc[0])
    assert pd.isna(transformed["TotalCharges"].iloc[0])
    assert pd.isna(transformed["avg_monthly_spend"].iloc[0])
    assert pd.isna(transformed["charge_increase_ratio"].iloc[0])


def test_feature_engineer_bounds_charge_increase_ratio() -> None:
    rows = [
        _sample_row(tenure=12, MonthlyCharges=100.0, TotalCharges=0.0),
        _sample_row(tenure=12, MonthlyCharges=500.0, TotalCharges=12.0),
        _sample_row(tenure=12, MonthlyCharges=5.0, TotalCharges=2400.0),
    ]
    transformed = ChurnFeatureEngineer().fit_transform(pd.DataFrame(rows))
    ratios = transformed["charge_increase_ratio"].to_numpy()
    assert np.all(np.isfinite(ratios))
    assert np.all((ratios >= 0.25) & (ratios <= 4.0))
    # TotalCharges=0 fallback gives ratio 1.0 instead of 100.0
    assert ratios[0] == 1.0


def test_feature_engineer_tenure_zero_uses_monthly_charges() -> None:
    df = pd.DataFrame([_sample_row(tenure=0, MonthlyCharges=75.0, TotalCharges=0.0)])
    transformed = ChurnFeatureEngineer().fit_transform(df)
    assert transformed["avg_monthly_spend"].iloc[0] == 75.0
    assert transformed["charge_increase_ratio"].iloc[0] == 1.0


def test_feature_engineer_caps_avg_monthly_spend() -> None:
    df = pd.DataFrame([_sample_row(tenure=1, MonthlyCharges=50.0, TotalCharges=50000.0)])
    transformed = ChurnFeatureEngineer().fit_transform(df)
    assert transformed["avg_monthly_spend"].iloc[0] == 500.0


def test_all_real_dataset_rows_pass_api_schema() -> None:
    df = load_clean_dataset()
    records = df[ALL_RAW_FEATURES].to_dict(orient="records")
    for row in records:
        CustomerFeatures(**row)


def test_model_calibration_and_tier_consistency() -> None:
    df = load_clean_dataset()
    X = df[ALL_RAW_FEATURES]
    y = df["Churn"].to_numpy(dtype=int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    artifact = joblib.load(DEFAULT_MODEL_PATH)
    probs = artifact["pipeline"].predict_proba(X_test)[:, 1]
    threshold = float(artifact["threshold"])

    # Calibration checks: mean predicted probability matches true rate & strong Brier score
    assert abs(float(probs.mean()) - float(y_test.mean())) < 0.03
    assert brier_score_loss(y_test, probs) < 0.15

    # Consistency check: every positive prediction must be High risk tier (0 contradictions)
    for prob in probs:
        p = float(prob)
        pred = p >= threshold
        tier = _assign_risk_tier(p, threshold)
        if pred:
            assert tier == "High"
        else:
            assert tier in {"Low", "Medium"}


def test_metrics_include_tuned_cv_params_and_selection() -> None:
    metrics_path = Path(DEFAULT_MODEL_PATH).parent / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    models = metrics["models"]
    assert set(models.keys()) == {"logistic_regression", "random_forest", "xgboost"}
    for name, row in models.items():
        assert isinstance(row.get("best_params"), dict) and len(row["best_params"]) > 0, name

    best_by_cv = max(models.keys(), key=lambda k: models[k]["cv_roc_auc"])
    assert metrics["best_model"] == best_by_cv


def test_business_cost_analysis_beats_default_threshold() -> None:
    metrics_path = Path(DEFAULT_MODEL_PATH).parent / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    policies = metrics["business_cost_analysis"]["policies"]

    default_val = policies["default_0.50"]["net_value_usd"]
    f1_val = policies["f1_optimal"]["net_value_usd"]
    cost_val = policies["cost_optimal"]["net_value_usd"]

    assert f1_val > default_val
    assert cost_val > f1_val
    assert policies["cost_optimal"]["recall"] > policies["default_0.50"]["recall"]


def test_subgroup_error_analysis_covers_contracts_and_tenures() -> None:
    metrics_path = Path(DEFAULT_MODEL_PATH).parent / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    subgroups = metrics["subgroup_error_analysis"]

    assert set(subgroups["Contract"].keys()) == {"Month-to-month", "One year", "Two year"}
    assert set(subgroups["tenure_bucket"].keys()) == {"0-12m", "13-36m", "37m+"}
    for slices in subgroups.values():
        for stats in slices.values():
            assert stats["count"] > 0
            assert abs(stats["mean_pred_prob"] - stats["actual_churn_rate"]) < 0.05

