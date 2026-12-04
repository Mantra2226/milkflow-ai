"""
SHAP TreeExplainer & plain-language risk driver translation for MilkFlow AI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.pipeline.features import FEATURE_COLUMNS


def compute_shap_values(model: xgb.XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    """
    Compute exact TreeSHAP values for each row in X.
    Tries `shap.TreeExplainer` first and falls back to XGBoost's native
    `pred_contribs=True` if SHAP encounters a model-header parsing mismatch.
    """
    try:
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X)
        if isinstance(vals, list):
            vals = vals[1]
        return np.asarray(vals, dtype=float)
    except Exception:
        booster = model.get_booster()
        dmatrix = xgb.DMatrix(X, feature_names=list(X.columns))
        contribs = booster.predict(dmatrix, pred_contribs=True)
        # Last column is bias term; drop it so shape matches X.columns
        return np.asarray(contribs[:, :-1], dtype=float)


def _format_driver_summary(feature: str, val: float) -> str:
    if np.isnan(val):
        return f"Recent indicator '{feature}' is unavailable"
    templates = {
        "rolling_7d_loss_rate": f"7-day historical loss rate is {val:.1%}",
        "rolling_14d_loss_rate": f"14-day historical loss rate is {val:.1%}",
        "rolling_7d_rejection_rate": f"Recent 7-day rejection rate is {val:.1%}",
        "rolling_7d_spoilage_rate": f"Recent 7-day spoilage rate is {val:.1%}",
        "rolling_7d_spillage_rate": f"Recent 7-day spillage event rate is {val:.1%}",
        "rolling_7d_avg_delay_mins": f"Route delivery delays averaged {val:.0f} mins over the past 7 days",
        "rolling_7d_cooler_downtime_rate": f"Receiving centre cooler downtime occurred on {val:.0%} of recent sessions",
        "rolling_7d_avg_cooler_temp_c": f"7-day average cooler temperature is elevated at {val:.1f} C",
        "rolling_7d_alcohol_fail_rate": f"7-day alcohol quality test failure rate is {val:.1%}",
        "rolling_7d_low_lactometer_rate": f"7-day abnormal lactometer reading rate is {val:.1%}",
        "rolling_7d_high_milk_temp_rate": f"7-day warm milk reception rate (>13 C) is {val:.1%}",
        "rolling_14d_repeat_fault_farmer_share": f"{val:.1%} of active suppliers had repeat quality flags in the prior 14 days",
        "rolling_7d_transit_variance_litres": f"7-day average transit volume variance is {val:.1f} L/day",
        "volume_ratio_7d_vs_30d": f"7-day collection volume is {val:.2f}x the 30-day baseline",
        "day_of_week": f"Day-of-week operational pattern (day index {int(val)})",
        "distance_km": f"Longer route distance ({val:.1f} km) increases transit exposure",
        "expected_duration_mins": f"Extended scheduled route duration ({val:.0f} mins)",
        "capacity_litres": f"Receiving centre capacity ({val:.0f} L) constraint factor",
        "cooler_installed": (
            "Satellite centre lacks mechanical cooling equipment"
            if int(round(val)) == 0
            else "Centre has mechanical cooling installed"
        ),
        "avg_ambient_temp_c": f"Warm ambient temperature ({val:.1f} C) elevates spoilage pressure",
        "total_rainfall_mm": f"Rainfall ({val:.1f} mm) increases route delay and handling spillage risk",
    }
    return templates.get(feature, f"{feature} = {val:.3f}")


def extract_top_drivers(
    X_row: pd.Series,
    shap_row: np.ndarray,
    feature_columns: list[str] = FEATURE_COLUMNS,
    top_k: int = 3,
) -> list[dict]:
    """Return top `top_k` risk drivers sorted by positive SHAP contribution."""
    indexed = list(zip(feature_columns, shap_row))
    # Prioritise positive risk-increasing drivers; fallback to largest magnitude if none > 0
    positive = [item for item in indexed if item[1] > 0]
    if len(positive) >= top_k:
        chosen = sorted(positive, key=lambda kv: kv[1], reverse=True)[:top_k]
    else:
        chosen = sorted(indexed, key=lambda kv: abs(kv[1]), reverse=True)[:top_k]

    drivers: list[dict] = []
    for feat, s_val in chosen:
        raw_val = float(X_row[feat]) if feat in X_row and pd.notna(X_row[feat]) else float("nan")
        drivers.append(
            {
                "feature": feat,
                "shap_value": round(float(s_val), 4),
                "direction": "increases_risk" if s_val >= 0 else "decreases_risk",
                "summary": _format_driver_summary(feat, raw_val),
            }
        )
    return drivers
