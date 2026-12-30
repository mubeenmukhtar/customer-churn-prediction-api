# Customer Churn Prediction API

A FastAPI service that estimates subscription cancellation risk for telecom customers and returns the top three SHAP factors behind each prediction.

Trained on the public **IBM Telco Customer Churn** dataset (7,043 records, 26.5% churn).

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Retrain model & charts (optional, artifacts are included)
python -m src.train

# Start API + web UI
uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000` for the browser UI or `http://127.0.0.1:8000/docs` for OpenAPI docs.

Docker:

```bash
docker build -t customer-churn-api .
docker run --rm -p 8000:8000 customer-churn-api
```

## Model Results

Models were compared using 5-fold stratified cross-validation on the training split (80%). The final model was picked strictly by CV ROC-AUC, and the decision threshold (`0.3142`) was tuned on out-of-fold probabilities to balance precision and recall without touching the test set.

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier | Test Recall |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (selected)** | **0.8476** | **0.8460** | **0.6533** | **0.1359** | **74.9%** |
| Random Forest | 0.8404 | 0.8385 | 0.6352 | 0.1413 | 72.7% |
| XGBoost | 0.8364 | 0.8351 | 0.6326 | 0.1427 | 71.7% |

Logistic Regression beat both tree models on ranking and probability calibration (mean predicted churn is within `+0.23%` of actual test churn). Average single-customer inference + SHAP explanation takes **18.2 ms**.

![ROC and PR Curves](reports/roc_pr_curves.png)

![SHAP Summary](reports/shap_summary.png)

## Notes & Bugs I Fixed Along the Way

- **Calibration drift from `class_weight="balanced"`:** My first run used `class_weight="balanced"`, which pushed mean predicted probabilities ~15 points above the true 26.5% base rate. Removing class weighting and tuning the decision threshold on CV out-of-fold predictions fixed calibration (Brier `0.1359`).
- **Ratio feature explosion on tenure=0:** `charge_increase_ratio` originally blew up to `100.0` for brand-new customers; clamping ratios to `[0.25, 4.0]` and bounding `avg_monthly_spend` prevented extreme outliers.
- **Invalid JSON & cross-field combos:** Added a custom validation handler so raw `NaN`/`Infinity` JSON payloads return HTTP `422` instead of `500`, and added a Pydantic model validator rejecting impossible service combinations (for example, `InternetService="No"` paired with `OnlineSecurity="Yes"`).

## API Endpoints

- `GET /` — web interface (`static/`)
- `GET /health` — returns `200` when the model is loaded, `503` otherwise
- `POST /predict` — single customer churn probability, risk tier, and top 3 SHAP drivers
- `POST /predict/batch` — batch scoring for up to 500 customers

## Tests

```bash
pytest -v
```

`24 / 24` passing tests covering preprocessing parity, feature bounds, hold-out metrics, SHAP output, schema validation, `NaN` handling, and CORS restrictions.
