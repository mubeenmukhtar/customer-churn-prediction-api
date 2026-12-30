"""Train, compare, evaluate, and export customer churn ML models.

Compares three classification algorithms on the real IBM Telco Customer Churn
dataset using stratified cross-validation, imbalance-aware metrics (ROC-AUC,
PR-AUC, F1, Precision, Recall), leak-free threshold tuning, and SHAP explainability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data_loader import load_clean_dataset  # noqa: E402
from src.features import ALL_RAW_FEATURES, build_preprocessing_pipeline  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Realistic telecom retention economics for threshold cost-benefit analysis
RETENTION_OFFER_COST = 50.0   # USD per contacted customer (TP + FP)
SAVED_CUSTOMER_VALUE = 300.0  # USD expected retained value per true churner caught (TP)

DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def find_best_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Find the probability threshold that maximizes F1-score (leak-free on OOF preds)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # Exclude the last point where threshold is undefined
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    offer_cost: float = RETENTION_OFFER_COST,
    saved_value: float = SAVED_CUSTOMER_VALUE,
) -> float:
    """Find the probability threshold maximizing net retention value on OOF preds."""
    grid = np.linspace(0.05, 0.85, 161)
    best_thr = 0.50
    best_val = -np.inf
    for thr in grid:
        preds = (y_proba >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        net_val = tp * (saved_value - offer_cost) - fp * offer_cost
        if net_val > best_val:
            best_val = net_val
            best_thr = float(thr)
    return best_thr


def evaluate_threshold_policy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    offer_cost: float = RETENTION_OFFER_COST,
    saved_value: float = SAVED_CUSTOMER_VALUE,
) -> dict[str, Any]:
    """Evaluate a decision threshold in both classification and dollar terms."""
    preds = (y_true * 0 + (y_proba >= threshold)).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    contacted = tp + fp
    net_usd = float(tp * (saved_value - offer_cost) - fp * offer_cost)
    per_1k = net_usd * (1000.0 / max(len(y_true), 1))
    return {
        "threshold": round(float(threshold), 4),
        "customers_contacted": contacted,
        "true_positives": tp,
        "false_positives": fp,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "net_value_usd": round(net_usd, 2),
        "net_value_per_1000_usd": round(per_1k, 2),
    }


def compute_subgroup_error_analysis(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Break down hold-out performance by contract type and tenure bucket."""
    eval_df = X_test.copy()
    eval_df["y_true"] = y_test
    eval_df["y_proba"] = y_proba
    eval_df["y_pred"] = (y_proba >= threshold).astype(int)
    eval_df["tenure_bucket"] = pd.cut(
        eval_df["tenure"],
        bins=[-1, 12, 36, 1000],
        labels=["0-12m", "13-36m", "37m+"],
    ).astype(str)

    report: dict[str, dict[str, dict[str, Any]]] = {}
    for group_col in ("Contract", "tenure_bucket"):
        slices: dict[str, dict[str, Any]] = {}
        for val, grp in eval_df.groupby(group_col, observed=False):
            yt = grp["y_true"].to_numpy()
            yp = grp["y_proba"].to_numpy()
            yhat = grp["y_pred"].to_numpy()
            auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else None
            slices[str(val)] = {
                "count": int(len(grp)),
                "actual_churn_rate": round(float(yt.mean()), 4),
                "mean_pred_prob": round(float(yp.mean()), 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
                "f1": round(float(f1_score(yt, yhat, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yhat, zero_division=0)), 4),
                "brier": round(float(brier_score_loss(yt, yp)), 4),
            }
        report[group_col] = slices
    return report


def save_calibration_and_cost_plot(
    y_test: np.ndarray,
    y_proba: np.ndarray,
    best_name: str,
    cost_summary: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot reliability (calibration) curve and net retention savings vs threshold."""
    prob_true, prob_pred = calibration_curve(
        y_test, y_proba, n_bins=10, strategy="quantile"
    )
    brier = float(brier_score_loss(y_test, y_proba))
    display_name = DISPLAY_NAMES.get(best_name, best_name.replace("_", " ").title())

    fig, (ax_cal, ax_cost) = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor="#ffffff")

    # Left: Calibration curve
    ax_cal.set_facecolor("#ffffff")
    ax_cal.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax_cal.plot(
        prob_pred,
        prob_true,
        marker="o",
        linewidth=2,
        color="#111827",
        label=f"{display_name} (Brier={brier:.4f})",
    )
    ax_cal.set_title("Probability Calibration (10 Quantile Bins)", fontsize=11.5, fontweight="bold")
    ax_cal.set_xlabel("Mean Predicted Churn Probability")
    ax_cal.set_ylabel("Observed Churn Frequency")
    ax_cal.set_xlim(0, 1)
    ax_cal.set_ylim(0, 1)
    ax_cal.legend(loc="upper left", fontsize=8.8)
    ax_cal.grid(alpha=0.3)

    # Right: Expected net savings vs probability threshold
    ax_cost.set_facecolor("#ffffff")
    thresholds = np.linspace(0.05, 0.85, 161)
    offer_cost = float(cost_summary["offer_cost_usd"])
    saved_val = float(cost_summary["saved_customer_value_usd"])
    net_vals = []
    for thr in thresholds:
        preds = (y_proba >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (y_test == 1)))
        fp = int(np.sum((preds == 1) & (y_test == 0)))
        net_vals.append(tp * (saved_val - offer_cost) - fp * offer_cost)

    ax_cost.plot(thresholds, net_vals, linewidth=2, color="#111827", label="Net retention value")
    ax_cost.axhline(0, color="#9ca3af", linestyle=":", linewidth=1)

    markers = [
        ("default_0.50", "Default (0.50)", "#6b7280", "s"),
        ("f1_optimal", "F1-Optimal", "#2563eb", "^"),
        ("cost_optimal", "Cost-Optimal", "#15803d", "o"),
    ]
    for key, label, color, mk in markers:
        pol = cost_summary["policies"][key]
        ax_cost.scatter(
            [pol["threshold"]],
            [pol["net_value_usd"]],
            color=color,
            marker=mk,
            s=64,
            zorder=5,
            label=f"{label}: thr={pol['threshold']:.2f} (${pol['net_value_usd']:,.0f})",
        )

    ax_cost.set_title(
        f"Business Value vs. Threshold (Offer=\\${offer_cost:.0f}, Save=\\${saved_val:.0f})",
        fontsize=11.2,
        fontweight="bold",
    )
    ax_cost.set_xlabel("Decision Threshold")
    ax_cost.set_ylabel("Hold-Out Net Retention Value (USD)")
    ax_cost.legend(loc="lower left", fontsize=8.3)
    ax_cost.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def build_candidate_models() -> dict[str, Any]:
    """Define the three candidate ML algorithms outputting calibrated probabilities.

    Imbalance is handled downstream via leak-free F1 threshold tuning on
    out-of-fold CV probabilities rather than distorting predicted probabilities
    with class reweighting.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            alpha=2.0,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def build_param_grids() -> dict[str, dict[str, list[Any]]]:
    """Compact hyperparameter search grids tuned inside 5-fold Stratified CV."""
    return {
        "logistic_regression": {
            "model__alpha": [0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
        },
        "random_forest": {
            "model__max_depth": [6, 10, 14],
            "model__min_samples_leaf": [3, 5, 10],
        },
        "xgboost": {
            "model__max_depth": [3, 4, 5],
            "model__learning_rate": [0.03, 0.05, 0.1],
        },
    }


def save_roc_pr_plot(
    y_test: np.ndarray,
    model_probas: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Plot and save side-by-side ROC and Precision-Recall curves for all models."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))

    for name, probs in model_probas.items():
        label_name = DISPLAY_NAMES.get(name, name.replace("_", " ").title())
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{label_name} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        ax_pr.plot(rec, prec, linewidth=2, label=f"{label_name} (AP = {pr_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax_roc.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)

    baseline_rate = float(y_test.mean())
    ax_pr.axhline(baseline_rate, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline_rate:.2f})")
    ax_pr.set_title("Precision-Recall Curve Comparison", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right")
    ax_pr.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_shap_summary_plot(
    best_pipeline: Pipeline,
    best_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str],
    output_path: Path,
) -> np.ndarray:
    """Compute SHAP values for the winning model and save a global summary plot.

    Returns a background sample array (for fast inference-time SHAP explanations).
    """
    preprocessor = best_pipeline.named_steps["preprocessor"]
    model = best_pipeline.named_steps["model"]

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # Keep a compact background sample (200 rows) for fast SHAP initialization
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_train_t), size=min(200, len(X_train_t)), replace=False)
    background_sample = X_train_t[bg_idx]

    # Sample up to 400 test rows for crisp global summary plot
    sample_test = X_test_t[: min(400, len(X_test_t))]

    if best_name == "logistic_regression":
        masker = shap.maskers.Independent(background_sample, max_samples=len(background_sample))
        explainer = shap.LinearExplainer(model, masker)
        shap_values = explainer.shap_values(sample_test)
    else:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample_test)
        # RandomForest returns shape (n_samples, n_features, 2) or list of 2 arrays
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

    # Clean feature names for readable plot labels
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    display_name = DISPLAY_NAMES.get(best_name, best_name.replace("_", " ").title())

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        sample_test,
        feature_names=clean_names,
        max_display=12,
        show=False,
    )
    plt.title(
        f"Top Churn Drivers — SHAP Summary ({display_name})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return background_sample


def train_and_evaluate() -> dict[str, Any]:
    """Run full training, CV, evaluation, plotting, and model serialization."""
    df = load_clean_dataset()
    X = df[ALL_RAW_FEATURES]
    y = df["Churn"].to_numpy(dtype=int)

    # 1. Stratified 80/20 split preserves the ~26.5% churn rate in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    candidates = build_candidate_models()
    param_grids = build_param_grids()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    oof_probas: dict[str, np.ndarray] = {}
    test_probas: dict[str, np.ndarray] = {}
    tuned_thresholds: dict[str, float] = {}

    for name, estimator in candidates.items():
        base_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline()),
                ("model", estimator),
            ]
        )

        # Tune hyperparameters strictly inside 5-fold Stratified CV on training split
        search = GridSearchCV(
            estimator=base_pipe,
            param_grid=param_grids[name],
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        pipe = search.best_estimator_
        cv_roc_auc = float(search.best_score_)
        clean_params = {
            k.replace("model__", ""): v for k, v in search.best_params_.items()
        }

        # Leak-free out-of-fold probabilities for F1 threshold tuning
        oof_proba = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        best_threshold = find_best_f1_threshold(y_train, oof_proba)

        # Evaluate tuned model on untouched held-out test set
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= best_threshold).astype(int)

        results[name] = {
            "cv_roc_auc": round(cv_roc_auc, 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_brier": round(float(brier_score_loss(y_test, y_proba)), 4),
            "test_log_loss": round(float(log_loss(y_test, y_proba)), 4),
            "mean_predicted_prob": round(float(y_proba.mean()), 4),
            "optimal_threshold": round(best_threshold, 4),
            "best_params": clean_params,
        }
        fitted_pipelines[name] = pipe
        oof_probas[name] = oof_proba
        test_probas[name] = y_proba
        tuned_thresholds[name] = best_threshold

    # Select winning model strictly by CV ROC-AUC (no test-set leakage)
    best_name = max(results, key=lambda k: results[k]["cv_roc_auc"])
    best_pipeline = fitted_pipelines[best_name]
    best_threshold = tuned_thresholds[best_name]
    best_oof_proba = oof_probas[best_name]
    best_test_proba = test_probas[best_name]

    # Business cost-matrix threshold comparison (thresholds tuned strictly on OOF CV)
    cost_opt_threshold = find_cost_optimal_threshold(y_train, best_oof_proba)
    business_cost_analysis = {
        "offer_cost_usd": RETENTION_OFFER_COST,
        "saved_customer_value_usd": SAVED_CUSTOMER_VALUE,
        "bayes_theoretical_threshold": round(RETENTION_OFFER_COST / SAVED_CUSTOMER_VALUE, 4),
        "policies": {
            "default_0.50": evaluate_threshold_policy(y_test, best_test_proba, 0.50),
            "f1_optimal": evaluate_threshold_policy(y_test, best_test_proba, best_threshold),
            "cost_optimal": evaluate_threshold_policy(y_test, best_test_proba, cost_opt_threshold),
        },
    }

    # Subgroup error analysis on untouched hold-out test set
    subgroup_analysis = compute_subgroup_error_analysis(
        X_test, y_test, best_test_proba, best_threshold
    )

    feature_names = list(
        best_pipeline.named_steps["preprocessor"]
        .named_steps["column_transformer"]
        .get_feature_names_out()
    )

    # Save charts
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_roc_pr_plot(y_test, test_probas, REPORTS_DIR / "roc_pr_curves.png")
    save_calibration_and_cost_plot(
        y_test=y_test,
        y_proba=best_test_proba,
        best_name=best_name,
        cost_summary=business_cost_analysis,
        output_path=REPORTS_DIR / "calibration_and_cost.png",
    )
    background_sample = save_shap_summary_plot(
        best_pipeline=best_pipeline,
        best_name=best_name,
        X_train=X_train,
        X_test=X_test,
        feature_names=feature_names,
        output_path=REPORTS_DIR / "shap_summary.png",
    )

    # Save model artifact bundle
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "threshold": best_threshold,
        "feature_names": feature_names,
        "background_sample": background_sample,
    }
    joblib.dump(artifact, MODELS_DIR / "churn_model.joblib")

    # Save metrics summary JSON
    summary = {
        "dataset": "IBM Telco Customer Churn (7,043 rows)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "selection_metric": "cv_roc_auc",
        "best_model": best_name,
        "models": results,
        "business_cost_analysis": business_cost_analysis,
        "subgroup_error_analysis": subgroup_analysis,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    summary = train_and_evaluate()
    print(f"\n=== Model Comparison Results (Held-Out Test Set, True Churn Rate: {summary['test_churn_rate']:.4f}) ===")
    for name, m in summary["models"].items():
        marker = " <-- WINNER (by CV AUC)" if name == summary["best_model"] else ""
        print(
            f"{name:20s} | CV AUC: {m['cv_roc_auc']:.4f} | Test AUC: {m['test_roc_auc']:.4f} "
            f"| PR-AUC: {m['test_pr_auc']:.4f} | F1: {m['test_f1']:.4f} "
            f"| Prec: {m['test_precision']:.4f} | Rec: {m['test_recall']:.4f} "
            f"| Brier: {m['test_brier']:.4f} | LogLoss: {m['test_log_loss']:.4f} "
            f"| MeanP: {m['mean_predicted_prob']:.4f} | Thr: {m['optimal_threshold']:.3f}"
            f" | Params: {m['best_params']}{marker}"
        )
    print(f"\nSaved best model to: {MODELS_DIR / 'churn_model.joblib'}")
    print(f"Saved metrics to:    {MODELS_DIR / 'metrics.json'}")
    print(f"Saved charts to:     {REPORTS_DIR}")


if __name__ == "__main__":
    main()
