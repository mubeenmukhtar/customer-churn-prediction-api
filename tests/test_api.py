"""Automated API & ML inference test suite using pytest and FastAPI TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import src.api as api_module
from src.api import app

HIGH_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 191.0,
}

LOW_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 64.5,
    "TotalCharges": 3870.0,
}


@pytest.fixture(scope="module")
def client():
    """Start FastAPI with lifespan so the ML model loads once for the test module."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] in {"logistic_regression", "random_forest", "xgboost"}
    assert 0.0 < body["threshold"] < 1.0


def test_health_returns_503_when_model_missing(client: TestClient) -> None:
    saved = api_module.predictor
    api_module.predictor = None
    try:
        response = client.get("/health")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "model_not_loaded"
        assert body["model_loaded"] is False
    finally:
        api_module.predictor = saved


def test_frontend_ui_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Customer Churn Predictor" in response.text


def test_predict_high_risk_customer(client: TestClient) -> None:
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_probability"] >= body["threshold_used"]
    assert body["churn_prediction"] is True
    assert body["risk_tier"] == "High"
    assert len(body["top_risk_factors"]) == 3
    for factor in body["top_risk_factors"]:
        assert "feature" in factor
        assert "shap_impact" in factor
        assert factor["direction"] in {"increases_risk", "decreases_risk"}


def test_predict_low_risk_customer(client: TestClient) -> None:
    response = client.post("/predict", json=LOW_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_probability"] < body["threshold_used"] * 0.5
    assert body["churn_prediction"] is False
    assert body["risk_tier"] == "Low"
    assert len(body["top_risk_factors"]) == 3


def test_predict_batch(client: TestClient) -> None:
    response = client.post(
        "/predict/batch",
        json={"customers": [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["risk_tier"] == "High"
    assert body["predictions"][1]["risk_tier"] == "Low"


def test_predict_empty_batch_returns_422(client: TestClient) -> None:
    response = client.post("/predict/batch", json={"customers": []})
    assert response.status_code == 422


def test_predict_incomplete_payload_returns_422(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={"tenure": 60, "MonthlyCharges": 50.0, "TotalCharges": 3000.0},
    )
    assert response.status_code == 422


def test_predict_extra_or_typo_field_returns_422(client: TestClient) -> None:
    payload = dict(HIGH_RISK_CUSTOMER)
    payload["contract"] = "Two year"  # lowercase typo
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_input_returns_422(client: TestClient) -> None:
    bad_payload = dict(HIGH_RISK_CUSTOMER)
    bad_payload["tenure"] = -5
    bad_payload["Contract"] = "Lifetime"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_contradictory_internet_services_returns_422(client: TestClient) -> None:
    bad_payload = dict(HIGH_RISK_CUSTOMER)
    bad_payload["InternetService"] = "No"
    bad_payload["OnlineSecurity"] = "Yes"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_contradictory_phone_services_returns_422(client: TestClient) -> None:
    bad_payload = dict(HIGH_RISK_CUSTOMER)
    bad_payload["PhoneService"] = "No"
    bad_payload["MultipleLines"] = "Yes"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_contradictory_tenure_zero_total_charges_returns_422(
    client: TestClient,
) -> None:
    bad_payload = dict(HIGH_RISK_CUSTOMER)
    bad_payload["tenure"] = 0
    bad_payload["TotalCharges"] = 5000.0
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_nan_json_returns_422_not_500(client: TestClient) -> None:
    response = client.post(
        "/predict",
        content='{"tenure": 12, "MonthlyCharges": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_predict_absurd_total_charges_returns_422(client: TestClient) -> None:
    bad_payload = dict(HIGH_RISK_CUSTOMER)
    bad_payload["tenure"] = 1
    bad_payload["MonthlyCharges"] = 50.0
    bad_payload["TotalCharges"] = 50000.0
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_boolean_senior_citizen_returns_422(client: TestClient) -> None:
    bad_payload = dict(HIGH_RISK_CUSTOMER)
    bad_payload["SeniorCitizen"] = True
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_cors_blocks_unlisted_origin(client: TestClient) -> None:
    response = client.options(
        "/predict",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    allow_origin = response.headers.get("access-control-allow-origin")
    assert allow_origin not in {"*", "https://evil.example.com"}


def test_telemetry_headers_attached_and_propagated(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert len(res.headers.get("x-request-id", "")) == 12
    assert float(res.headers["x-process-time-ms"]) >= 0.0

    traced = client.post(
        "/predict",
        json=HIGH_RISK_CUSTOMER,
        headers={"X-Request-ID": "req-abc-123"},
    )
    assert traced.status_code == 200
    assert traced.headers.get("x-request-id") == "req-abc-123"
    assert float(traced.headers["x-process-time-ms"]) >= 0.0


def test_static_modular_assets_served(client: TestClient) -> None:
    for path in ("/static/styles.css", "/static/app.js", "/static/scene.js"):
        res = client.get(path)
        assert res.status_code == 200, f"Failed to serve {path}"
        assert len(res.content) > 500


def test_cors_preflight_restricts_headers_to_content_type(client: TestClient) -> None:
    res = client.options(
        "/predict",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert res.status_code == 200
    allow_headers = res.headers.get("access-control-allow-headers", "")
    assert allow_headers != "*"
    assert "content-type" in allow_headers.lower()

