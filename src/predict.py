"""Inference and per-customer SHAP explanation engine.

Loads the serialized model bundle once and provides single and batch
predictions with human-readable risk tiers and top SHAP risk factors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.features import ALL_RAW_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"


def _clean_feature_label(raw_name: str) -> str:
    """Make scikit-learn ColumnTransformer feature names human-readable."""
    return (
        raw_name.replace("num__", "")
        .replace("cat__", "")
        .replace("_", " ")
        .strip()
    )


def _assign_risk_tier(probability: float, threshold: float) -> str:
    """Map churn probability to a risk bucket aligned with the decision threshold."""
    if probability >= threshold:
        return "High"
    if probability >= threshold * 0.5:
        return "Medium"
    return "Low"


class ChurnPredictor:
    """Thread-safe prediction + SHAP explanation wrapper for the trained pipeline."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `python -m src.train` first."
            )

        artifact = joblib.load(model_path)
        self.pipeline = artifact["pipeline"]
        self.model_name: str = artifact["model_name"]
        self.threshold: float = float(artifact["threshold"])
        self.feature_names: list[str] = list(artifact["feature_names"])
        self.clean_feature_names: list[str] = [
            _clean_feature_label(n) for n in self.feature_names
        ]

        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.model = self.pipeline.named_steps["model"]
        background = artifact["background_sample"]

        if self.model_name == "logistic_regression":
            masker = shap.maskers.Independent(background, max_samples=len(background))
            self.explainer = shap.LinearExplainer(self.model, masker)
        else:
            self.explainer = shap.TreeExplainer(self.model)

    def _compute_shap_row(self, X_transformed: np.ndarray) -> np.ndarray:
        """Return 2D SHAP array of shape (n_samples, n_features) for class 1 (churn)."""
        shap_vals = self.explainer.shap_values(X_transformed)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]
        return np.atleast_2d(shap_vals)

    def _top_factors(self, shap_row: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        """Extract the top K features with largest absolute SHAP impact."""
        top_indices = np.argsort(np.abs(shap_row))[::-1][:top_k]
        factors: list[dict[str, Any]] = []
        for idx in top_indices:
            impact = float(shap_row[idx])
            factors.append(
                {
                    "feature": self.clean_feature_names[int(idx)],
                    "shap_impact": round(impact, 4),
                    "direction": "increases_risk" if impact > 0 else "decreases_risk",
                }
            )
        return factors

    def predict_batch(
        self, customers: list[dict[str, Any]], top_k: int = 3
    ) -> list[dict[str, Any]]:
        """Score a list of customer records and return predictions + SHAP factors."""
        if not customers:
            return []

        missing_cols = [
            col for col in ALL_RAW_FEATURES if any(col not in row for row in customers)
        ]
        if missing_cols:
            raise ValueError(f"Missing required customer features: {missing_cols}")

        df = pd.DataFrame(customers)[ALL_RAW_FEATURES]
        # Preprocess once and reuse for both inference and SHAP explanations
        X_transformed = self.preprocessor.transform(df)
        probas = self.model.predict_proba(X_transformed)[:, 1]
        shap_matrix = self._compute_shap_row(X_transformed)

        outputs: list[dict[str, Any]] = []
        for i, prob in enumerate(probas):
            prob_float = float(prob)
            outputs.append(
                {
                    "churn_probability": round(prob_float, 4),
                    "churn_prediction": bool(prob_float >= self.threshold),
                    "risk_tier": _assign_risk_tier(prob_float, self.threshold),
                    "threshold_used": round(self.threshold, 4),
                    "model_name": self.model_name,
                    "top_risk_factors": self._top_factors(shap_matrix[i], top_k=top_k),
                }
            )
        return outputs

    def predict_one(self, customer: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        """Score a single customer record."""
        return self.predict_batch([customer], top_k=top_k)[0]


def main() -> None:
    """Quick CLI smoke test using one high-risk customer example."""
    predictor = ChurnPredictor()
    sample_customer = {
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
    result = predictor.predict_one(sample_customer)
    print("Sample High-Risk Customer Prediction:")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
