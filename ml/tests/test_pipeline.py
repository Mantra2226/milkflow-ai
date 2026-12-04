"""
Comprehensive unit and integration tests for MilkFlow AI data & ML pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.models.anomaly import score_route_anomalies
from src.pipeline.features import FEATURE_COLUMNS, TARGET_COLUMNS, build_route_day_features
from src.pipeline.preprocess import validate_and_clean_dataframe
from src.pipeline.schemas import RiskWatchlistResponseSchema
from src.service.inference import score_collections_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"


def test_messy_upload_validation_and_cleaning() -> None:
    messy_df = pd.read_csv(RAW_DIR / "synthetic_sample_messy_upload.csv")
    cleaned_df, summary = validate_and_clean_dataframe(messy_df)

    assert summary.records_received == len(messy_df)
    assert summary.records_accepted + summary.records_rejected == summary.records_received
    assert summary.records_rejected == 11
    assert summary.records_cleaned >= 5
    assert summary.status == "completed_with_warnings"
    assert summary.is_synthetic is True
    assert summary.data_source == "synthetic_demo_data"
    assert (cleaned_df["centre_id"] == cleaned_df["centre_id"].str.strip().str.upper()).all()
    assert (cleaned_df["route_id"] == cleaned_df["route_id"].str.strip().str.upper()).all()

    error_fields = {iss.field for iss in summary.validation_issues if iss.severity == "error"}
    assert "record_id" in error_fields
    assert "centre_id" in error_fields


def test_validation_rejects_cross_field_and_referential_errors() -> None:
    base_df = pd.read_csv(RAW_DIR / "synthetic_daily_collections.csv").head(5).copy()
    centres_df = pd.read_csv(RAW_DIR / "synthetic_collection_centres.csv")
    routes_df = pd.read_csv(RAW_DIR / "synthetic_routes.csv")
    farmers_df = pd.read_csv(RAW_DIR / "synthetic_farmers.csv")

    # 1. Duplicate record_id
    base_df.loc[1, "record_id"] = base_df.loc[0, "record_id"]
    # 2. Route belonging to another centre
    other_route = routes_df[routes_df["centre_id"] != base_df.loc[2, "centre_id"]].iloc[0]["route_id"]
    base_df.loc[2, "route_id"] = other_route
    # 3. loss_litres mismatch
    base_df.loc[3, "loss_litres"] = float(base_df.loc[3, "litres_collected"]) + 10.0
    # 4. loss_category='none' while rejection_flag=1
    base_df.loc[4, "rejection_flag"] = 1
    base_df.loc[4, "loss_category"] = "none"
    base_df.loc[4, "litres_accepted"] = 0.0
    base_df.loc[4, "loss_litres"] = base_df.loc[4, "litres_collected"]

    cleaned_df, summary = validate_and_clean_dataframe(
        base_df,
        centres_df=centres_df,
        routes_df=routes_df,
        farmers_df=farmers_df,
    )
    assert summary.records_accepted == 1
    assert summary.records_rejected == 4


def test_feature_engineering_has_no_data_leakage() -> None:
    raw_df = pd.read_csv(RAW_DIR / "synthetic_daily_collections.csv").head(3000)
    routes_df = pd.read_csv(RAW_DIR / "synthetic_routes.csv")
    centres_df = pd.read_csv(RAW_DIR / "synthetic_collection_centres.csv")

    cleaned_df, _ = validate_and_clean_dataframe(raw_df)
    features_df = build_route_day_features(
        cleaned_df,
        raw_dir=Path("nonexistent_dir"),
        include_targets=True,
        routes_df=routes_df,
        centres_df=centres_df,
    )

    assert len(FEATURE_COLUMNS) == 21
    forbidden = set(TARGET_COLUMNS) | {
        "daily_loss_rate",
        "daily_rejection_rate",
        "daily_spoilage_rate",
        "daily_spillage_rate",
        "total_loss_litres",
        "avg_delay_mins",
        "cooler_downtime_rate",
        "alcohol_fail_rate",
        "low_lactometer_rate",
        "high_milk_temp_rate",
        "daily_repeat_fault_farmer_share",
        "transit_variance_litres",
    }
    assert not (set(FEATURE_COLUMNS) & forbidden)

    first_days = features_df.sort_values(["route_id", "collection_date"]).groupby("route_id").head(1)
    assert first_days["rolling_7d_loss_rate"].isna().all()
    assert first_days["rolling_14d_loss_rate"].isna().all()
    assert first_days["rolling_14d_repeat_fault_farmer_share"].isna().all()


def test_end_to_end_inference_and_centre_watchlist() -> None:
    raw_df = pd.read_csv(RAW_DIR / "synthetic_daily_collections.csv")
    centres_df = pd.read_csv(RAW_DIR / "synthetic_collection_centres.csv")
    routes_df = pd.read_csv(RAW_DIR / "synthetic_routes.csv")
    farmers_df = pd.read_csv(RAW_DIR / "synthetic_farmers.csv")

    recent_dates = sorted(raw_df["collection_date"].unique())[-20:]
    subset_df = raw_df[raw_df["collection_date"].isin(recent_dates)].copy()

    # Injected DataFrames (no raw_dir CSV dependency)
    res_all = score_collections_dataframe(
        subset_df,
        entity_type="all",
        centres_df=centres_df,
        routes_df=routes_df,
        farmers_df=farmers_df,
        raw_dir=Path("nonexistent_dir"),
    )
    RiskWatchlistResponseSchema(**res_all)
    assert "validation_summary" not in res_all
    assert res_all["data_source"] == "synthetic_demo_data"
    assert res_all["is_synthetic"] is True
    assert res_all["as_of_date"] == recent_dates[-1]
    assert len(res_all["items"]) == 16  # 10 routes + 6 centres

    route_items = [it for it in res_all["items"] if it["entity_type"] == "route"]
    centre_items = [it for it in res_all["items"] if it["entity_type"] == "centre"]
    assert len(route_items) == 10
    assert len(centre_items) == 6

    res_routes = score_collections_dataframe(subset_df, entity_type="route", include_validation_summary=True)
    assert len(res_routes["items"]) == 10
    assert "validation_summary" in res_routes

    scores = [item["risk_score"] for item in res_all["items"]]
    assert scores == sorted(scores, reverse=True)
    for item in res_all["items"]:
        assert 0 <= item["risk_score"] <= 100
        assert item["risk_level"] in {"Low", "Medium", "High"}
        assert len(item["drivers"]) > 0
        assert len(item["recommended_actions"]) > 0


def test_persisted_anomaly_detector_on_single_row() -> None:
    import joblib

    detector = joblib.load(ARTIFACTS_DIR / "anomaly_detector.joblib")
    raw_df = pd.read_csv(RAW_DIR / "synthetic_daily_collections.csv")
    recent_dates = sorted(raw_df["collection_date"].unique())[-10:]
    subset_df = raw_df[raw_df["collection_date"].isin(recent_dates)].copy()
    cleaned_df, _ = validate_and_clean_dataframe(subset_df)
    features_df = build_route_day_features(cleaned_df, raw_dir=RAW_DIR, include_targets=False).dropna(
        subset=["rolling_7d_loss_rate"]
    )
    one_row = features_df.tail(1)
    scored = score_route_anomalies(one_row, detector)
    assert len(scored) == 1
    assert scored["is_anomaly"].dtype == bool


def test_calibration_and_metrics_integrity() -> None:
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    val_m = metrics["validation_metrics"]
    test_m = metrics["test_metrics"]
    assert val_m["xgboost_calibrated"]["brier_score"] <= val_m["xgboost_uncalibrated"]["brier_score"]
    assert test_m["xgboost_calibrated"]["brier_score"] < test_m["logistic_regression"]["brier_score"]
    assert test_m["xgboost_calibrated"]["f1"] >= test_m["xgboost_uncalibrated"]["f1"]
    assert test_m["xgboost_calibrated"]["roc_auc"] >= 0.65
    assert metrics["submodel_test_metrics"]["target_rejection"]["roc_auc"] >= 0.65


def test_data_dictionary_covers_all_csv_columns() -> None:
    cols = pd.read_csv(RAW_DIR / "synthetic_daily_collections.csv", nrows=1).columns
    dd_text = (DOCS_DIR / "data_dictionary.md").read_text(encoding="utf-8")
    missing = [c for c in cols if f"`{c}`" not in dd_text]
    assert not missing, f"Columns missing from docs/data_dictionary.md: {missing}"
