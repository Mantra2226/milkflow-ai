"""
Baseline and validation-tuned, calibrated XGBoost training & evaluation pipeline.
"""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.models.anomaly import fit_anomaly_detector
from src.pipeline.features import FEATURE_COLUMNS, TARGET_COLUMNS

MODEL_VERSION = "xgb-risk-v1.1.0"


def _precision_at_top_k_frac(
    y_true: np.ndarray, y_scores: np.ndarray, top_frac: float = 0.20
) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    k = max(1, int(np.ceil(n * top_frac)))
    top_idx = np.argsort(y_scores)[::-1][:k]
    return float(np.mean(y_true[top_idx]))


def _evaluate_predictions(
    y_true: np.ndarray, y_scores: np.ndarray, threshold: float = 0.50
) -> dict[str, float]:
    y_pred = (y_scores >= threshold).astype(int)
    roc = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else 0.0
    pr = average_precision_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, np.clip(y_scores, 0.0, 1.0))
    p_at_20 = _precision_at_top_k_frac(y_true, y_scores, top_frac=0.20)
    return {
        "roc_auc": round(float(roc), 4),
        "pr_auc": round(float(pr), 4),
        "f1": round(float(f1), 4),
        "brier_score": round(float(brier), 4),
        "precision_at_top_20pct": round(float(p_at_20), 4),
    }


def fit_platt_params(raw_probs_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
    """
    Fit monotonic Platt (sigmoid) probability calibration on validation logits.
    Returns pure float parameters `{"a": slope, "b": intercept}`.
    """
    p = np.clip(raw_probs_val, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    if len(np.unique(y_val)) < 2:
        return {"a": 1.0, "b": 0.0}

    lr = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    lr.fit(logits.reshape(-1, 1), y_val)
    a = float(lr.coef_[0][0])
    b = float(lr.intercept_[0])
    if a <= 0.05:
        base_rate = float(np.clip(np.mean(y_val), 1e-4, 1.0 - 1e-4))
        a = 1.0
        b = float(np.log(base_rate / (1.0 - base_rate)) - np.mean(logits))
    return {"a": round(a, 6), "b": round(b, 6)}


def apply_platt_params(raw_probs: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Apply stored monotonic Platt calibration parameters to predicted probabilities."""
    p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    z = params["a"] * logits + params["b"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _best_f1_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.linspace(0.08, 0.75, 68):
        score = f1_score(y_val, (probs_val >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 3)


def _calibrate_if_helpful(raw_probs_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
    """Fit Platt calibration and keep it only if it improves validation Brier score."""
    params = fit_platt_params(raw_probs_val, y_val)
    raw_brier = brier_score_loss(y_val, np.clip(raw_probs_val, 0.0, 1.0))
    cal_probs = apply_platt_params(raw_probs_val, params)
    cal_brier = brier_score_loss(y_val, np.clip(cal_probs, 0.0, 1.0))
    if cal_brier < raw_brier - 1e-4:
        return params
    return {"a": 1.0, "b": 0.0}


def _tune_xgb_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int = 42,
) -> tuple[XGBClassifier, dict]:
    """Run deterministic validation grid search with early stopping on X_val."""
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    balanced_weight = round(float(neg / max(pos, 1)), 4)

    grid = itertools.product(
        [2, 3, 4],           # max_depth
        [0.03, 0.06],        # learning_rate
        [3, 8],              # min_child_weight
        [0.75, 1.0],         # colsample_bytree
        [1.0, 3.0],          # reg_lambda
        [1.0, balanced_weight],  # scale_pos_weight
    )

    best_model: XGBClassifier | None = None
    best_params: dict = {}
    best_score = -1.0

    y_val_arr = y_val.to_numpy()
    for max_depth, lr, mcw, colsample, reg_lam, spw in grid:
        model = XGBClassifier(
            n_estimators=300,
            max_depth=max_depth,
            learning_rate=lr,
            min_child_weight=mcw,
            colsample_bytree=colsample,
            reg_lambda=reg_lam,
            subsample=0.8,
            scale_pos_weight=spw,
            early_stopping_rounds=20,
            random_state=seed,
            eval_metric="logloss",
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        val_probs = model.predict_proba(X_val)[:, 1]
        roc = roc_auc_score(y_val_arr, val_probs) if len(np.unique(y_val_arr)) > 1 else 0.0
        pr = average_precision_score(y_val_arr, val_probs) if len(np.unique(y_val_arr)) > 1 else 0.0
        combo_score = 0.5 * roc + 0.5 * pr
        if combo_score > best_score:
            best_score = combo_score
            best_model = model
            best_params = {
                "max_depth": max_depth,
                "learning_rate": lr,
                "min_child_weight": mcw,
                "colsample_bytree": colsample,
                "reg_lambda": reg_lam,
                "scale_pos_weight": spw,
                "best_iteration": int(getattr(model, "best_iteration", model.n_estimators)),
            }

    assert best_model is not None
    return best_model, best_params


def train_and_evaluate(
    features_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict:
    """Run chronological split, tune & calibrate XGBoost + baselines, and persist artifacts."""
    project_root = Path(__file__).resolve().parents[2]
    if features_path is None:
        features_path = project_root / "data" / "processed" / "route_day_features.csv"
    if artifacts_dir is None:
        artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_path)
    df = (
        df.dropna(subset=["rolling_7d_loss_rate"])
        .sort_values(["collection_date", "route_id"])
        .reset_index(drop=True)
    )

    unique_dates = sorted(df["collection_date"].unique())
    if len(unique_dates) < 150:
        raise ValueError(f"Expected at least 150 unique dates for split, got {len(unique_dates)}")

    train_dates = set(unique_dates[:120])
    val_dates = set(unique_dates[120:150])
    test_dates = set(unique_dates[150:])

    train_df = df[df["collection_date"].isin(train_dates)].copy()
    val_df = df[df["collection_date"].isin(val_dates)].copy()
    test_df = df[df["collection_date"].isin(test_dates)].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_high_loss"].astype(int)
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["target_high_loss"].astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target_high_loss"].astype(int)

    # 1. Heuristic Baseline (rolling 14d loss rate)
    heur_val_scores = np.clip(
        val_df["rolling_14d_loss_rate"].fillna(0.0).to_numpy() / 0.16, 0.0, 1.0
    )
    heur_test_scores = np.clip(
        test_df["rolling_14d_loss_rate"].fillna(0.0).to_numpy() / 0.16, 0.0, 1.0
    )
    heur_val_metrics = _evaluate_predictions(y_val.to_numpy(), heur_val_scores, threshold=0.50)
    heur_test_metrics = _evaluate_predictions(y_test.to_numpy(), heur_test_scores, threshold=0.50)

    # 2. Logistic Regression Baseline
    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_val_scores = lr_pipe.predict_proba(X_val)[:, 1]
    lr_test_scores = lr_pipe.predict_proba(X_test)[:, 1]
    lr_val_metrics = _evaluate_predictions(y_val.to_numpy(), lr_val_scores)
    lr_test_metrics = _evaluate_predictions(y_test.to_numpy(), lr_test_scores)

    # 3. Validation-Tuned & Platt-Calibrated Primary XGBoost Classifier
    xgb_model, primary_best_params = _tune_xgb_classifier(X_train, y_train, X_val, y_val)
    xgb_val_raw = xgb_model.predict_proba(X_val)[:, 1]
    xgb_test_raw = xgb_model.predict_proba(X_test)[:, 1]

    calibrator_params = _calibrate_if_helpful(xgb_val_raw, y_val.to_numpy())
    xgb_val_cal = apply_platt_params(xgb_val_raw, calibrator_params)
    xgb_test_cal = apply_platt_params(xgb_test_raw, calibrator_params)

    primary_threshold = _best_f1_threshold(y_val.to_numpy(), xgb_val_cal)

    xgb_val_uncal_metrics = _evaluate_predictions(y_val.to_numpy(), xgb_val_raw, threshold=0.50)
    xgb_test_uncal_metrics = _evaluate_predictions(y_test.to_numpy(), xgb_test_raw, threshold=0.50)
    xgb_val_metrics = _evaluate_predictions(
        y_val.to_numpy(), xgb_val_cal, threshold=primary_threshold
    )
    xgb_test_metrics = _evaluate_predictions(
        y_test.to_numpy(), xgb_test_cal, threshold=primary_threshold
    )

    # 4. Sub-target XGBoost Classifiers (tuned + calibrated + validation thresholds)
    submodels: dict[str, XGBClassifier] = {}
    submodel_calibrators: dict[str, dict[str, float]] = {}
    submodel_thresholds: dict[str, float] = {}
    submodel_test_metrics: dict[str, dict[str, float]] = {}
    submodel_best_params: dict[str, dict] = {}

    for target_col in [t for t in TARGET_COLUMNS if t != "target_high_loss"]:
        y_sub_train = train_df[target_col].astype(int)
        y_sub_val = val_df[target_col].astype(int)
        y_sub_test = test_df[target_col].astype(int)

        sub_clf, sub_params = _tune_xgb_classifier(X_train, y_sub_train, X_val, y_sub_val)
        sub_val_raw = sub_clf.predict_proba(X_val)[:, 1]
        sub_test_raw = sub_clf.predict_proba(X_test)[:, 1]

        sub_cal = _calibrate_if_helpful(sub_val_raw, y_sub_val.to_numpy())
        sub_val_probs = apply_platt_params(sub_val_raw, sub_cal)
        sub_test_probs = apply_platt_params(sub_test_raw, sub_cal)
        sub_thr = _best_f1_threshold(y_sub_val.to_numpy(), sub_val_probs)

        submodels[target_col] = sub_clf
        submodel_calibrators[target_col] = sub_cal
        submodel_thresholds[target_col] = sub_thr
        submodel_best_params[target_col] = sub_params
        submodel_test_metrics[target_col] = _evaluate_predictions(
            y_sub_test.to_numpy(), sub_test_probs, threshold=sub_thr
        )

    # 5. Fit and persist IsolationForest anomaly detector on training period only
    anomaly_detector = fit_anomaly_detector(train_df)
    joblib.dump(anomaly_detector, artifacts_dir / "anomaly_detector.joblib")

    # Save primary XGBoost model
    xgb_model_path = artifacts_dir / "xgb_risk_model.json"
    xgb_model.save_model(xgb_model_path)

    # Save submodels, calibrators, thresholds & feature metadata
    feature_medians = {col: float(X_train[col].median()) for col in FEATURE_COLUMNS}
    bundle_path = artifacts_dir / "xgb_submodels.joblib"
    joblib.dump(
        {
            "model_version": MODEL_VERSION,
            "feature_columns": FEATURE_COLUMNS,
            "feature_medians": feature_medians,
            "calibrator_params": calibrator_params,
            "decision_threshold": primary_threshold,
            "best_params": primary_best_params,
            "submodels": submodels,
            "submodel_calibrators": submodel_calibrators,
            "submodel_thresholds": submodel_thresholds,
        },
        bundle_path,
    )

    # Feature importances (gain)
    importances = dict(
        sorted(
            zip(FEATURE_COLUMNS, [round(float(x), 4) for x in xgb_model.feature_importances_]),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    metrics_payload = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "synthetic_demo_data",
        "is_synthetic": True,
        "splits": {
            "train": {
                "start": min(train_dates),
                "end": max(train_dates),
                "rows": len(train_df),
                "positive_rate": round(float(y_train.mean()), 4),
            },
            "validation": {
                "start": min(val_dates),
                "end": max(val_dates),
                "rows": len(val_df),
                "positive_rate": round(float(y_val.mean()), 4),
            },
            "test": {
                "start": min(test_dates),
                "end": max(test_dates),
                "rows": len(test_df),
                "positive_rate": round(float(y_test.mean()), 4),
            },
        },
        "best_params": {
            "primary": primary_best_params,
            "submodels": submodel_best_params,
        },
        "calibration": {
            "primary_platt_params": calibrator_params,
            "decision_thresholds": {
                "target_high_loss": primary_threshold,
                **submodel_thresholds,
            },
        },
        "validation_metrics": {
            "heuristic_baseline": heur_val_metrics,
            "logistic_regression": lr_val_metrics,
            "xgboost_uncalibrated": xgb_val_uncal_metrics,
            "xgboost_calibrated": xgb_val_metrics,
        },
        "test_metrics": {
            "heuristic_baseline": heur_test_metrics,
            "logistic_regression": lr_test_metrics,
            "xgboost_uncalibrated": xgb_test_uncal_metrics,
            "xgboost_calibrated": xgb_test_metrics,
        },
        "submodel_test_metrics": submodel_test_metrics,
        "top_feature_importances": dict(list(importances.items())[:10]),
    }

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main() -> None:
    metrics = train_and_evaluate()
    print(f"Trained {metrics['model_version']} on synthetic_demo_data")
    print("Splits:", json.dumps(metrics["splits"], indent=2))
    print("\nPrimary XGBoost Best Params:", metrics["best_params"]["primary"])
    print("Decision Thresholds:", metrics["calibration"]["decision_thresholds"])
    print("\nHeld-Out Test Metrics:")
    for model_name, vals in metrics["test_metrics"].items():
        print(f"  {model_name:22s} -> {vals}")
    print("\nSub-target Test Metrics (Calibrated XGBoost):")
    for sub_name, vals in metrics["submodel_test_metrics"].items():
        print(f"  {sub_name:22s} -> {vals}")


if __name__ == "__main__":
    main()
