# Customer Churn Prediction API

[![CI](https://github.com/mubeenmukhtar/customer-churn-prediction-api/actions/workflows/ci.yml/badge.svg)](https://github.com/mubeenmukhtar/customer-churn-prediction-api/actions/workflows/ci.yml)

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

Docker (runs as non-root `appuser`):

```bash
docker build -t customer-churn-api .
docker run --rm -p 8000:8000 customer-churn-api
```

## Model Results

All three candidate models were hyperparameter-tuned with 5-fold stratified cross-validation (`GridSearchCV`) on the 80% training split (`5,634` customers) and evaluated once on the untouched 20% hold-out split (`1,409` customers, `26.54%` true churn). The final model was selected strictly by CV ROC-AUC, and decision thresholds were tuned on out-of-fold probabilities without touching the test set.

| Model | Tuned Parameters | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier | Test Recall |
|---|---|---:|---:|---:|---:|---:|
| **XGBoost (selected)** | `max_depth=3, lr=0.03` | **0.8493** | **0.8475** | **0.6650** | **0.1347** | **73.3%** |
| Logistic Regression | `alpha=0.25` | 0.8478 | 0.8454 | 0.6516 | 0.1363 | 73.8% |
| Random Forest | `max_depth=6, min_leaf=5` | 0.8476 | 0.8435 | 0.6601 | 0.1365 | 75.4% |

Tuned XGBoost led on CV ROC-AUC, held-out ROC-AUC, PR-AUC, F1 (`0.6365`), and probability calibration (Brier `0.1347`, mean predicted probability `0.2662` vs. actual `0.2654`, `+0.08%` bias).

![ROC and PR Curves](reports/roc_pr_curves.png)

![SHAP Summary](reports/shap_summary.png)

## Cost-Matrix Threshold & Subgroup Analysis

Instead of stopping at F1, `src/train.py` compares three retention policies on the hold-out split assuming a **$50** retention offer and **$300** saved customer value (Bayes theoretical cutoff `0.1667`):

| Policy | Threshold | Contacted | Precision | Recall | Net Value (Test Split) | Value / 1k Customers |
|---|---:|---:|---:|---:|---:|---:|
| Default | `0.500` | 291 | 67.7% | 52.7% | $44,550 | $31,618 |
| F1-Optimal (API default) | `0.344` | 487 | 56.3% | 73.3% | $57,850 | $41,057 |
| **Cost-Optimal (OOF-tuned)** | **`0.190`** | **684** | **47.1%** | **86.1%** | **$62,400** | **$44,287** |

Switching from the default `0.50` cutoff to the OOF cost-optimal threshold (`0.190`) adds **+$17,850 (+40.1%)** in net retention value on the hold-out set.

**Subgroup error check:** Calibration holds tightly across contract types (`Month-to-month`: `42.8%` pred vs `42.6%` actual; `One year`: `10.8%` vs `12.0%`; `Two year`: `3.5%` vs `2.7%`). However, applying the single global `0.344` threshold yields `0%` recall on `Two year` contracts because their base churn rate is only `2.7%` — a reminder that long-term contract retention requires a lower segment-specific threshold if targeted separately.

![Calibration and Business Cost Curve](reports/calibration_and_cost.png)

## Notes & Bugs Fixed Along the Way

- **Calibration drift from `class_weight="balanced"`:** Early runs used `class_weight="balanced"`, which pushed mean predicted probabilities ~15 points above the true `26.5%` base rate. Removing class weighting and tuning the threshold on out-of-fold CV predictions restored calibration (Brier `0.1347`).
- **Default XGBoost overfitting:** Before CV grid search, default XGBoost (`max_depth=6, lr=0.3`) overfit the 5.6k training split and trailed Logistic Regression (`0.8351` vs `0.8460`). Constraining tree depth (`max_depth=3`) and lowering learning rate (`0.03`) via 5-fold CV lifted XGBoost to first place across every metric.
- **Ratio feature explosion on `tenure=0`:** `charge_increase_ratio` originally spiked to `100.0` for brand-new customers; clamping ratios to `[0.25, 4.0]` and bounding `avg_monthly_spend` eliminated extreme outliers.
- **Invalid JSON & cross-field combos:** Added a custom validation handler so raw `NaN`/`Infinity` JSON payloads return HTTP `422` instead of `500`, and added a Pydantic model validator rejecting impossible service combinations (for example, `InternetService="No"` paired with `OnlineSecurity="Yes"`).

## API Endpoints & Telemetry

Every response includes `X-Request-ID` (propagated if supplied by the caller, otherwise generated) and `X-Process-Time-Ms` headers, backed by structured JSON request logging.

- `GET /` — web interface (`static/`)
- `GET /health` — returns `200` when the model is loaded, `503` otherwise
- `POST /predict` — single customer churn probability, risk tier, and top 3 SHAP drivers
- `POST /predict/batch` — batch scoring for up to 500 customers

## Tests

```bash
pytest -v
```

`30 / 30` passing tests (also run automatically via GitHub Actions on every push and PR to `main`) covering preprocessing parity, feature bounds, tuned CV metrics, cost-matrix and subgroup checks, SHAP output, schema validation, `NaN` handling, telemetry headers, and CORS restrictions.
