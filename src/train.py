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
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data_loader import load_clean_dataset  # noqa: E402
from src.features import ALL_RAW_FEATURES, build_preprocessing_pipeline  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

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
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_probas: dict[str, np.ndarray] = {}
    tuned_thresholds: dict[str, float] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline()),
                ("model", estimator),
            ]
        )

        # Leak-free 5-fold out-of-fold probabilities on training data
        oof_proba = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        cv_roc_auc = float(roc_auc_score(y_train, oof_proba))
        best_threshold = find_best_f1_threshold(y_train, oof_proba)

        # Fit on full training split & evaluate on untouched held-out test set
        pipe.fit(X_train, y_train)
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
        }
        fitted_pipelines[name] = pipe
        test_probas[name] = y_proba
        tuned_thresholds[name] = best_threshold

    # Select winning model strictly by CV ROC-AUC (no test-set leakage)
    best_name = max(results, key=lambda k: results[k]["cv_roc_auc"])
    best_pipeline = fitted_pipelines[best_name]
    best_threshold = tuned_thresholds[best_name]

    feature_names = list(
        best_pipeline.named_steps["preprocessor"]
        .named_steps["column_transformer"]
        .get_feature_names_out()
    )

    # Save charts
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_roc_pr_plot(y_test, test_probas, REPORTS_DIR / "roc_pr_curves.png")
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
            f"| MeanP: {m['mean_predicted_prob']:.4f} | Thr: {m['optimal_threshold']:.3f}{marker}"
        )
    print(f"\nSaved best model to: {MODELS_DIR / 'churn_model.joblib'}")
    print(f"Saved metrics to:    {MODELS_DIR / 'metrics.json'}")
    print(f"Saved charts to:     {REPORTS_DIR}")


if __name__ == "__main__":
    main()
