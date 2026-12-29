# Customer Churn Prediction API & SHAP Explainability

An end-to-end Machine Learning system that predicts **calibrated** customer churn probabilities, assigns threshold-aligned risk tiers (`Low` / `Medium` / `High`), explains **why** each customer is at risk using **SHAP**, and serves real-time predictions through a **FastAPI** backend, interactive **Web UI**, and **Docker** container.

---

## Key Highlights
- **Real-World Dataset:** Trained on the **IBM Telco Customer Churn** dataset (`7,043` customers, `26.54%` churn rate).
- **Zero Train/Serve Skew & Safe Feature Engineering:** Domain feature engineering (`ChurnFeatureEngineer`) preserves `NaN` values for downstream median imputation, bounds ratio outliers (`[0.25, 4.0]`), and runs inside a single serialized `scikit-learn` `Pipeline` transformed once per request.
- **Leak-Free Selection & Threshold Tuning:** 5-fold stratified cross-validation strictly selects the winning model by **CV ROC-AUC** and tunes the F1-optimal probability threshold on out-of-fold predictions—the 20% held-out test set is used strictly for final evaluation.
- **Calibrated Probabilities (Verified):** Mean predicted probability **`0.2677`** vs. true test churn rate **`0.2654`** (only `+0.0023` bias), **Brier Score `0.1359`**, and **Log-Loss `0.4154`**.
- **Per-Customer Explainability:** Uses identical `shap.maskers.Independent` maskers at training and serving time to return the **Top 3 SHAP risk drivers** on every API call.
- **Hardened Production API + UI + Docker + Tests:** All 19 fields strictly required (`extra="forbid"`), cross-field domain validation (0/7,043 real rows rejected), `NaN`-safe HTTP `422` handling, configurable `ALLOWED_ORIGINS` CORS, HTTP `503` unhealthy `/health`, minimal light enterprise Web UI with auto-synced dependent fields, `Dockerfile`, and **`24/24` passing `pytest` tests** (`18.2 ms` avg single inference, `46.6 ms` for a 500-row batch).

---

## Model Comparison (Held-Out Test Set: 1,409 Customers | True Churn Rate: `0.2654`)

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | PR-AUC | F1-Score | Precision | Recall | Brier Score | Log-Loss | Mean Pred Prob | Tuned Thr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.8476** | **0.8460** | 0.6533 | 0.6271 | 0.5395 | **0.7487** | **0.1359** | **0.4154** | 0.2677 | 0.314 |
| XGBoost | 0.8451 | 0.8439 | 0.6507 | **0.6350** | **0.5603** | 0.7326 | 0.1364 | 0.4192 | 0.2634 | 0.332 |
| Random Forest | 0.8447 | 0.8417 | **0.6548** | 0.6080 | 0.5538 | 0.6738 | 0.1363 | 0.4186 | 0.2680 | 0.374 |

### Probability Calibration Check (Winning Logistic Regression)

| Predicted Probability Bin | Test Customers | Mean Predicted Prob | Actual Churn Rate |
| :--- | :---: | :---: | :---: |
| `[0.0 – 0.2)` | 734 | 0.066 | 0.067 |
| `[0.2 – 0.4)` | 252 | 0.292 | 0.310 |
| `[0.4 – 0.6)` | 218 | 0.491 | 0.477 |
| `[0.6 – 0.8)` | 166 | 0.696 | 0.663 |
| `[0.8 – 1.0)` | 39 | 0.840 | 0.846 |

> **Why unweighted models + threshold tuning?** Class reweighting (`class_weight="balanced"`) inflated predicted probabilities by `+14.8%` (`Brier = 0.1651`). Training unweighted calibrated models and handling class imbalance via leak-free F1 threshold tuning cut Brier score to **`0.1359`**, improved Recall to **`74.87%`**, and ensured `churn_prediction == true` always aligns with `risk_tier == "High"`.

### Evaluation Curves
![ROC and Precision-Recall Curves](reports/roc_pr_curves.png)

### Global Churn Drivers (SHAP)
![SHAP Summary Plot](reports/shap_summary.png)

---

## Project Structure

```text
customer-churn-prediction-api/
├── data/
│   └── telco_churn.csv         # Real IBM Telco Customer Churn dataset (7,043 rows)
├── models/
│   ├── churn_model.joblib      # Serialized preprocessing + winning model + SHAP background
│   └── metrics.json            # Full evaluation & calibration metrics across all 3 models
├── reports/
│   ├── roc_pr_curves.png       # ROC & Precision-Recall curve comparison
│   └── shap_summary.png        # Top 12 global SHAP churn drivers
├── src/
│   ├── data_loader.py          # Downloads & cleans IBM Telco dataset
│   ├── features.py             # NaN-preserving domain feature engineering + ColumnTransformer
│   ├── train.py                # 5-fold CV selection, calibration checks, plots & export
│   ├── predict.py              # Single-pass inference + threshold-aligned risk tiers + SHAP
│   └── api.py                  # Hardened FastAPI backend (/predict, /predict/batch, /health, /)
├── static/
│   └── index.html              # Minimal light enterprise Web UI with grouped fields & samples
├── tests/
│   ├── test_api.py             # API schema, NaN/CORS, domain validation & 503 tests (17 tests)
│   └── test_pipeline.py        # Feature engineering, schema parity & calibration tests (7 tests)
├── Dockerfile                  # Production python:3.12-slim container with HEALTHCHECK
├── .dockerignore
├── pyproject.toml              # pytest configuration (pythonpath, testpaths)
├── requirements.txt
└── README.md
```

---

## Quickstart

### Option A: Local Python
```bash
git clone https://github.com/mubeenmukhtar/customer-churn-prediction-api.git
cd customer-churn-prediction-api
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_loader
python -m src.train
uvicorn src.api:app --reload
```

### Option B: Docker
```bash
docker build -t churn-prediction-api .
docker run -p 8000:8000 churn-prediction-api
```

- **Interactive Web UI:** http://127.0.0.1:8000/
- **Swagger API Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

### Run Automated Tests (`24/24` passing)
```bash
pytest -v
```

---

## Example API Request & Response

### Request (`POST /predict`)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "TotalCharges": 191.0
  }'
```

### Response
```json
{
  "churn_probability": 0.8373,
  "churn_prediction": true,
  "risk_tier": "High",
  "threshold_used": 0.3142,
  "model_name": "logistic_regression",
  "top_risk_factors": [
    {
      "feature": "tenure",
      "shap_impact": 0.7763,
      "direction": "increases_risk"
    },
    {
      "feature": "is new month to month",
      "shap_impact": 0.6227,
      "direction": "increases_risk"
    },
    {
      "feature": "Contract Month-to-month",
      "shap_impact": 0.2801,
      "direction": "increases_risk"
    }
  ]
}
```
