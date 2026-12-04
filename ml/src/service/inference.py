"""
End-to-end risk scoring inference service for MilkFlow AI.

Provides `score_collections_dataframe(...)` returning the schema-validated
JSON contract defined in `docs/api_data_contract.md` for `GET /api/v1/risks`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.models.anomaly import detect_route_anomalies, score_route_anomalies
from src.models.explain import compute_shap_values, extract_top_drivers
from src.models.recommend import recommend_actions_from_drivers
from src.models.train import apply_platt_params
from src.pipeline.features import FEATURE_COLUMNS, build_route_day_features
from src.pipeline.preprocess import validate_and_clean_dataframe
from src.pipeline.schemas import RiskWatchlistResponseSchema


def _risk_band(score: int) -> Literal["Low", "Medium", "High"]:
    """Map calibrated 0-100 probability risk score to watchlist risk bands."""
    if score >= 55:
        return "High"
    if score >= 25:
        return "Medium"
    return "Low"


def score_collections_dataframe(
    raw_df: pd.DataFrame,
    as_of_date: str | None = None,
    entity_type: Literal["route", "centre", "all"] = "all",
    include_validation_summary: bool = False,
    centres_df: pd.DataFrame | None = None,
    routes_df: pd.DataFrame | None = None,
    farmers_df: pd.DataFrame | None = None,
    artifacts_dir: Path | None = None,
    raw_dir: Path | None = None,
) -> dict:
    """
    Clean, engineer features, score routes & collection centres with calibrated
    XGBoost, detect anomalies using the persisted IsolationForest, and generate
    SHAP drivers + operational recommendations.
    """
    if entity_type not in {"route", "centre", "all"}:
        raise ValueError(f"Unsupported entity_type '{entity_type}'; expected route, centre, or all")

    project_root = Path(__file__).resolve().parents[2]
    if artifacts_dir is None:
        artifacts_dir = project_root / "artifacts"
    if raw_dir is None:
        raw_dir = project_root / "data" / "raw"

    cleaned_df, validation_summary = validate_and_clean_dataframe(
        raw_df,
        centres_df=centres_df,
        routes_df=routes_df,
        farmers_df=farmers_df,
        raw_dir=raw_dir,
    )
    if cleaned_df.empty:
        payload = RiskWatchlistResponseSchema(
            as_of_date=as_of_date,
            model_version="unavailable",
            data_source="synthetic_demo_data",
            is_synthetic=True,
            validation_summary=validation_summary if include_validation_summary else None,
            items=[],
        )
        return payload.model_dump(exclude_none=True)

    features_df = build_route_day_features(
        cleaned_df,
        raw_dir=raw_dir,
        include_targets=False,
        routes_df=routes_df,
        centres_df=centres_df,
    )
    if as_of_date is None:
        as_of_date = str(features_df["collection_date"].max())

    # Score anomalies with persisted IsolationForest (fallback only if artifact absent)
    anomaly_path = artifacts_dir / "anomaly_detector.joblib"
    if anomaly_path.exists():
        anomaly_detector = joblib.load(anomaly_path)
        anomaly_df = score_route_anomalies(features_df, anomaly_detector)
    else:
        anomaly_df = detect_route_anomalies(features_df)
    features_df = pd.concat([features_df, anomaly_df], axis=1)

    target_df = features_df[features_df["collection_date"] == as_of_date].copy()
    if target_df.empty:
        payload = RiskWatchlistResponseSchema(
            as_of_date=as_of_date,
            model_version="unavailable",
            data_source="synthetic_demo_data",
            is_synthetic=True,
            validation_summary=validation_summary if include_validation_summary else None,
            items=[],
        )
        return payload.model_dump(exclude_none=True)

    # Load calibrated model artifacts
    xgb_model = XGBClassifier()
    xgb_model.load_model(artifacts_dir / "xgb_risk_model.json")
    bundle = joblib.load(artifacts_dir / "xgb_submodels.joblib")
    model_version: str = bundle.get("model_version", "xgb-risk-v1.1.0")
    feature_cols: list[str] = bundle.get("feature_columns", FEATURE_COLUMNS)
    calibrator_params: dict[str, float] | None = bundle.get("calibrator_params")
    submodels: dict[str, XGBClassifier] = bundle.get("submodels", {})
    sub_calibrators: dict[str, dict[str, float]] = bundle.get("submodel_calibrators", {})
    sub_thresholds: dict[str, float] = bundle.get("submodel_thresholds", {})

    X_target = target_df[feature_cols].copy()
    raw_probs = xgb_model.predict_proba(X_target)[:, 1]
    cal_probs = (
        apply_platt_params(raw_probs, calibrator_params)
        if calibrator_params is not None
        else raw_probs
    )
    shap_matrix = compute_shap_values(xgb_model, X_target)

    # Calibrated sub-target probabilities & validation thresholds
    loss_type_map = {
        "target_rejection": "rejection",
        "target_spoilage": "spoilage",
        "target_spillage": "spillage",
    }
    sub_probs: dict[str, list[float]] = {}
    type_thresholds: dict[str, float] = {}
    for sub_key, sub_clf in submodels.items():
        ltype = loss_type_map.get(sub_key, sub_key)
        raw_sub = sub_clf.predict_proba(X_target)[:, 1]
        if sub_key in sub_calibrators:
            cal_sub = apply_platt_params(raw_sub, sub_calibrators[sub_key])
        else:
            cal_sub = raw_sub
        sub_probs[ltype] = cal_sub.tolist()
        type_thresholds[ltype] = float(sub_thresholds.get(sub_key, 0.35))

    date_compact = as_of_date.replace("-", "")
    route_items: list[dict] = []
    route_records_for_centre: list[dict] = []

    for pos_idx, (_, row) in enumerate(target_df.iterrows()):
        prob = float(np.clip(cal_probs[pos_idx], 0.0, 1.0))
        risk_score = int(round(prob * 100))
        risk_level = _risk_band(risk_score)

        predicted_loss_types = [
            ltype
            for ltype, p_list in sub_probs.items()
            if p_list[pos_idx] >= type_thresholds.get(ltype, 0.35)
        ]
        if not predicted_loss_types and risk_level in {"Medium", "High"} and sub_probs:
            best_type = max(sub_probs.keys(), key=lambda lt: sub_probs[lt][pos_idx])
            predicted_loss_types = [best_type]

        drivers = extract_top_drivers(
            X_target.iloc[pos_idx],
            shap_matrix[pos_idx],
            feature_columns=feature_cols,
            top_k=3,
        )
        recommended_actions = recommend_actions_from_drivers(drivers, risk_level=risk_level)

        route_id = str(row["route_id"])
        item = {
            "risk_id": f"RSK-{route_id}-{date_compact}",
            "entity_type": "route",
            "entity_id": route_id,
            "entity_name": str(row.get("route_name", route_id)),
            "centre_id": str(row["centre_id"]),
            "centre_name": str(row.get("centre_name", row["centre_id"])),
            "date": as_of_date,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "predicted_probability": round(prob, 4),
            "predicted_loss_types": sorted(predicted_loss_types),
            "is_anomaly": bool(row["is_anomaly"]),
            "anomaly_score": float(row["anomaly_score"]),
            "drivers": drivers,
            "recommended_actions": recommended_actions,
        }
        route_items.append(item)
        route_records_for_centre.append(
            {
                "pos_idx": pos_idx,
                "volume": max(float(row.get("total_litres_collected", 1.0)), 1.0),
                "prob": prob,
                "item": item,
            }
        )

    # Build Centre-Day watchlist items by aggregating route risks per collection centre
    centre_items: list[dict] = []
    if entity_type in {"centre", "all"}:
        grouped_by_centre: dict[str, list[dict]] = {}
        for rec in route_records_for_centre:
            cid = rec["item"]["centre_id"]
            grouped_by_centre.setdefault(cid, []).append(rec)

        for cid, recs in grouped_by_centre.items():
            vols = np.array([r["volume"] for r in recs], dtype=float)
            weights = vols / vols.sum()
            probs_arr = np.array([r["prob"] for r in recs], dtype=float)
            centre_prob = float(np.clip(0.6 * np.sum(weights * probs_arr) + 0.4 * np.max(probs_arr), 0.0, 1.0))
            c_score = int(round(centre_prob * 100))
            c_level = _risk_band(c_score)

            pos_indices = [r["pos_idx"] for r in recs]
            weighted_shap = np.average(shap_matrix[pos_indices], axis=0, weights=weights)
            weighted_x = pd.Series(
                np.average(X_target.iloc[pos_indices].fillna(0.0).to_numpy(), axis=0, weights=weights),
                index=feature_cols,
            )
            c_drivers = extract_top_drivers(
                weighted_x,
                weighted_shap,
                feature_columns=feature_cols,
                top_k=3,
            )
            c_actions = recommend_actions_from_drivers(c_drivers, risk_level=c_level)
            c_loss_types = sorted(
                {lt for r in recs for lt in r["item"]["predicted_loss_types"]}
            )
            c_name = recs[0]["item"]["centre_name"]

            centre_items.append(
                {
                    "risk_id": f"RSK-{cid}-{date_compact}",
                    "entity_type": "centre",
                    "entity_id": cid,
                    "entity_name": c_name,
                    "centre_id": cid,
                    "centre_name": c_name,
                    "date": as_of_date,
                    "risk_score": c_score,
                    "risk_level": c_level,
                    "predicted_probability": round(centre_prob, 4),
                    "predicted_loss_types": c_loss_types,
                    "is_anomaly": any(r["item"]["is_anomaly"] for r in recs),
                    "anomaly_score": min(r["item"]["anomaly_score"] for r in recs),
                    "drivers": c_drivers,
                    "recommended_actions": c_actions,
                }
            )

    if entity_type == "route":
        items = route_items
    elif entity_type == "centre":
        items = centre_items
    else:
        items = route_items + centre_items

    items.sort(key=lambda item: (item["risk_score"], item["predicted_probability"]), reverse=True)

    validated = RiskWatchlistResponseSchema(
        as_of_date=as_of_date,
        model_version=model_version,
        data_source="synthetic_demo_data",
        is_synthetic=True,
        validation_summary=validation_summary if include_validation_summary else None,
        items=items,
    )
    return validated.model_dump(exclude_none=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_df = pd.read_csv(project_root / "data" / "raw" / "synthetic_daily_collections.csv")
    response = score_collections_dataframe(raw_df, entity_type="all")

    out_path = project_root / "artifacts" / "sample_risk_response.json"
    out_path.write_text(json.dumps(response, indent=2), encoding="utf-8")
    print(f"Saved sample risk watchlist response -> {out_path}")
    print(
        f"As of: {response['as_of_date']} | Model: {response['model_version']} | "
        f"Items scored: {len(response['items'])} (routes + centres)"
    )
    for item in response["items"][:8]:
        print(
            f"  [{item['entity_type']:6s}] {item['entity_id']} ({item['entity_name']}): "
            f"score={item['risk_score']} [{item['risk_level']}] | "
            f"anomaly={item['is_anomaly']} | types={item['predicted_loss_types']}"
        )


if __name__ == "__main__":
    main()
