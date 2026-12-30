"""FastAPI backend for Customer Churn Prediction & SHAP Explainability.

Endpoints:
    GET  /              -> Interactive Web UI (static/index.html)
    GET  /health        -> Model & service health check (503 when unhealthy)
    POST /predict       -> Single customer prediction + top 3 SHAP risk factors
    POST /predict/batch -> Batch predictions for up to 500 customers
    GET  /docs          -> Auto-generated Swagger UI
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.predict import ChurnPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"

logger = logging.getLogger("churn_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
    ).split(",")
    if origin.strip()
]

SAMPLE_HIGH_RISK_DICT = {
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

INTERNET_ADDON_FIELDS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

predictor: ChurnPredictor | None = None


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively make validation error payloads JSON-safe (NaN/Inf/Exceptions)."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return str(obj)
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(item) for item in obj]
    return obj


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the trained model and SHAP explainer once at server startup."""
    global predictor
    predictor = ChurnPredictor()
    yield
    predictor = None


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "ML inference service predicting calibrated customer churn probability, "
        "risk tier, and per-customer SHAP risk factors."
    ),
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def request_telemetry_middleware(request: Request, call_next: Any) -> Any:
    """Attach a short request ID, latency header, and structured JSON log (no PII)."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info(
        json.dumps(
            {
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": elapsed_ms,
            }
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return HTTP 422 even when raw request payloads include NaN or Infinity."""
    return JSONResponse(
        status_code=422,
        content={"detail": _sanitize_for_json(exc.errors())},
    )


# ---------------------------------------------------------------------------
# Pydantic Request & Response Schemas
# ---------------------------------------------------------------------------
class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [SAMPLE_HIGH_RISK_DICT]},
    )

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=120, description="Months with the company")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, le=500.0)
    TotalCharges: float = Field(..., ge=0.0, le=50000.0)

    @field_validator("SeniorCitizen", mode="before")
    @classmethod
    def reject_boolean_senior_citizen(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("SeniorCitizen must be integer 0 or 1, not boolean.")
        return value

    @model_validator(mode="after")
    def validate_domain_consistency(self) -> "CustomerFeatures":
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError(
                "MultipleLines must be 'No phone service' when PhoneService is 'No'."
            )
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError(
                "MultipleLines cannot be 'No phone service' when PhoneService is 'Yes'."
            )

        if self.InternetService == "No":
            invalid = [
                f for f in INTERNET_ADDON_FIELDS if getattr(self, f) != "No internet service"
            ]
            if invalid:
                raise ValueError(
                    f"Fields {invalid} must be 'No internet service' when InternetService is 'No'."
                )
        else:
            invalid = [
                f for f in INTERNET_ADDON_FIELDS if getattr(self, f) == "No internet service"
            ]
            if invalid:
                raise ValueError(
                    f"Fields {invalid} cannot be 'No internet service' when InternetService is '{self.InternetService}'."
                )

        if self.tenure == 0 and self.TotalCharges > 0:
            raise ValueError("TotalCharges must be 0 when tenure is 0.")
        if self.tenure > 0:
            if self.MonthlyCharges > 0 and self.TotalCharges == 0:
                raise ValueError(
                    "TotalCharges must be greater than 0 when tenure > 0 and MonthlyCharges > 0."
                )
            max_expected_total = max(self.tenure * max(self.MonthlyCharges, 20.0) * 3.0, 500.0)
            hard_cap = self.tenure * 500.0
            if self.TotalCharges > min(max_expected_total, hard_cap):
                raise ValueError(
                    "TotalCharges is inconsistent with tenure and MonthlyCharges."
                )
        return self


class RiskFactor(BaseModel):
    feature: str
    shap_impact: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool
    risk_tier: Literal["Low", "Medium", "High"]
    threshold_used: float
    model_name: str
    top_risk_factors: list[RiskFactor]


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None
    threshold: float | None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the interactive HTML/JS frontend dashboard."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend UI not found.")
    return FileResponse(index_file)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Return service health and loaded model metadata (HTTP 503 if unhealthy)."""
    if predictor is None:
        payload = HealthResponse(
            status="model_not_loaded",
            model_loaded=False,
            model_name=None,
            threshold=None,
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=predictor.model_name,
        threshold=round(predictor.threshold, 4),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn probability, risk tier, and top 3 SHAP drivers for one customer."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    result = predictor.predict_one(customer.model_dump())
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict churn for a batch of customers (1 to 500 records)."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    records = [c.model_dump() for c in payload.customers]
    results = predictor.predict_batch(records)
    return BatchPredictionResponse(
        count=len(results),
        predictions=[PredictionResponse(**r) for r in results],
    )
