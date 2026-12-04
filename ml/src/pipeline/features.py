"""
Leakage-free feature engineering and target construction for MilkFlow AI.

Primary decision unit: Route-Day (`route_id`, `collection_date`).
All historical operational and outcome metrics are shifted by 1 day (`shift(1)`)
within each `route_id` prior to rolling aggregation so that day `t` predictions
never leak day `t` outcomes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "rolling_7d_loss_rate",
    "rolling_14d_loss_rate",
    "rolling_7d_rejection_rate",
    "rolling_7d_spoilage_rate",
    "rolling_7d_spillage_rate",
    "rolling_7d_avg_delay_mins",
    "rolling_7d_cooler_downtime_rate",
    "rolling_7d_avg_cooler_temp_c",
    "rolling_7d_alcohol_fail_rate",
    "rolling_7d_low_lactometer_rate",
    "rolling_7d_high_milk_temp_rate",
    "rolling_14d_repeat_fault_farmer_share",
    "rolling_7d_transit_variance_litres",
    "volume_ratio_7d_vs_30d",
    "day_of_week",
    "distance_km",
    "expected_duration_mins",
    "capacity_litres",
    "cooler_installed",
    "avg_ambient_temp_c",
    "total_rainfall_mm",
]

TARGET_COLUMNS: list[str] = [
    "target_high_loss",
    "target_rejection",
    "target_spoilage",
    "target_spillage",
]


def _load_reference_metadata(raw_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw_dir is None:
        raw_dir = Path(__file__).resolve().parents[2] / "data" / "raw"
    routes_path = raw_dir / "synthetic_routes.csv"
    centres_path = raw_dir / "synthetic_collection_centres.csv"

    routes_df = (
        pd.read_csv(routes_path)[
            ["route_id", "route_name", "centre_id", "distance_km", "expected_duration_mins"]
        ]
        if routes_path.exists()
        else pd.DataFrame()
    )
    centres_df = (
        pd.read_csv(centres_path)[
            ["centre_id", "centre_name", "capacity_litres", "cooler_installed"]
        ]
        if centres_path.exists()
        else pd.DataFrame()
    )
    return routes_df, centres_df


def build_route_day_features(
    cleaned_df: pd.DataFrame,
    raw_dir: Path | None = None,
    include_targets: bool = True,
    routes_df: pd.DataFrame | None = None,
    centres_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Aggregate cleaned collection records to Route-Day granularity and compute
    strictly pre-prediction rolling features.
    """
    if cleaned_df.empty:
        return pd.DataFrame()

    df = cleaned_df.copy()
    df["collection_date"] = pd.to_datetime(df["collection_date"])
    if "transit_variance_litres" not in df.columns:
        df["transit_variance_litres"] = (
            (df["litres_loaded"] - df["litres_received"]).clip(lower=0.0)
        )
    df["alcohol_fail_flag"] = 1 - pd.to_numeric(df["alcohol_test_pass"], errors="coerce").fillna(1)
    df["low_lactometer_flag"] = (
        pd.to_numeric(df["lactometer_reading"], errors="coerce") < 1.026
    ).astype(int)
    df["high_milk_temp_flag"] = (
        pd.to_numeric(df["milk_temp_c"], errors="coerce") > 13.0
    ).astype(int)

    # Ensure outcome columns exist safely (for forward scoring when outcomes may be absent)
    for col in ("loss_litres", "rejection_flag", "spoilage_flag", "spillage_flag"):
        if col not in df.columns:
            df[col] = np.nan

    # Farmer-level repeat quality fault indicator (computed up to day d, then shifted in route rolling)
    df["farmer_fault_flag"] = (
        (pd.to_numeric(df["rejection_flag"], errors="coerce").fillna(0) == 1)
        | (df["alcohol_fail_flag"] == 1)
        | (df["low_lactometer_flag"] == 1)
    ).astype(int)
    farmer_daily = (
        df.groupby(["route_id", "farmer_id", "collection_date"], as_index=False)["farmer_fault_flag"]
        .max()
        .sort_values(["route_id", "farmer_id", "collection_date"])
    )
    farmer_daily["farmer_14d_faults"] = farmer_daily.groupby(
        ["route_id", "farmer_id"], group_keys=False
    )["farmer_fault_flag"].transform(lambda s: s.rolling(window=14, min_periods=1).sum())
    farmer_daily["repeat_fault_farmer"] = (farmer_daily["farmer_14d_faults"] >= 2).astype(int)
    route_repeat_daily = farmer_daily.groupby(["route_id", "collection_date"], as_index=False).agg(
        daily_repeat_fault_farmer_share=("repeat_fault_farmer", "mean")
    )

    daily = (
        df.groupby(["route_id", "collection_date"], as_index=False)
        .agg(
            centre_id=("centre_id", "first"),
            delivery_count=("record_id", "count"),
            total_litres_collected=("litres_collected", "sum"),
            total_loss_litres=("loss_litres", "sum"),
            daily_rejection_rate=("rejection_flag", "mean"),
            daily_spoilage_rate=("spoilage_flag", "mean"),
            daily_spillage_rate=("spillage_flag", "mean"),
            avg_delay_mins=("delay_mins", "mean"),
            avg_route_duration_mins=("route_duration_mins", "mean"),
            avg_cooler_temp_c=("cooler_temp_c", "mean"),
            cooler_downtime_rate=("cooler_downtime_flag", "mean"),
            avg_milk_temp_c=("milk_temp_c", "mean"),
            alcohol_fail_rate=("alcohol_fail_flag", "mean"),
            low_lactometer_rate=("low_lactometer_flag", "mean"),
            high_milk_temp_rate=("high_milk_temp_flag", "mean"),
            transit_variance_litres=("transit_variance_litres", "sum"),
            avg_ambient_temp_c=("ambient_temp_c", "mean"),
            total_rainfall_mm=("rainfall_mm", "mean"),
        )
        .merge(route_repeat_daily, on=["route_id", "collection_date"], how="left")
        .sort_values(["route_id", "collection_date"])
        .reset_index(drop=True)
    )

    daily["daily_loss_rate"] = np.where(
        daily["total_litres_collected"] > 0,
        daily["total_loss_litres"] / daily["total_litres_collected"],
        0.0,
    )

    # Merge static route & centre metadata (injected DataFrames preferred; CSV fallback)
    if routes_df is None or centres_df is None:
        disk_routes, disk_centres = _load_reference_metadata(raw_dir)
        if routes_df is None:
            routes_df = disk_routes
        if centres_df is None:
            centres_df = disk_centres

    if routes_df is not None and not routes_df.empty:
        route_cols = [c for c in ["route_id", "route_name", "distance_km", "expected_duration_mins"] if c in routes_df.columns]
        daily = daily.merge(routes_df[route_cols], on="route_id", how="left")
    if "route_name" not in daily.columns:
        daily["route_name"] = daily["route_id"]
    if "distance_km" not in daily.columns:
        daily["distance_km"] = 20.0
    if "expected_duration_mins" not in daily.columns:
        daily["expected_duration_mins"] = 60

    if centres_df is not None and not centres_df.empty:
        centre_cols = [c for c in ["centre_id", "centre_name", "capacity_litres", "cooler_installed"] if c in centres_df.columns]
        daily = daily.merge(centres_df[centre_cols], on="centre_id", how="left")
    if "centre_name" not in daily.columns:
        daily["centre_name"] = daily["centre_id"]
    if "capacity_litres" not in daily.columns:
        daily["capacity_litres"] = 2000.0
    if "cooler_installed" not in daily.columns:
        daily["cooler_installed"] = 1

    daily["route_name"] = daily["route_name"].fillna(daily["route_id"])
    daily["centre_name"] = daily["centre_name"].fillna(daily["centre_id"])
    daily["distance_km"] = daily["distance_km"].fillna(20.0)
    daily["expected_duration_mins"] = daily["expected_duration_mins"].fillna(60)
    daily["capacity_litres"] = daily["capacity_litres"].fillna(2000.0)
    daily["cooler_installed"] = daily["cooler_installed"].fillna(True).astype(int)
    daily["day_of_week"] = daily["collection_date"].dt.day_of_week

    # Strictly pre-prediction rolling features (shift(1) per route_id)
    grouped = daily.groupby("route_id", group_keys=False)

    def _shifted_rolling(col: str, window: int) -> pd.Series:
        return grouped[col].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
        )

    daily["rolling_7d_loss_rate"] = _shifted_rolling("daily_loss_rate", 7)
    daily["rolling_14d_loss_rate"] = _shifted_rolling("daily_loss_rate", 14)
    daily["rolling_7d_rejection_rate"] = _shifted_rolling("daily_rejection_rate", 7)
    daily["rolling_7d_spoilage_rate"] = _shifted_rolling("daily_spoilage_rate", 7)
    daily["rolling_7d_spillage_rate"] = _shifted_rolling("daily_spillage_rate", 7)
    daily["rolling_7d_avg_delay_mins"] = _shifted_rolling("avg_delay_mins", 7)
    daily["rolling_7d_cooler_downtime_rate"] = _shifted_rolling("cooler_downtime_rate", 7)
    daily["rolling_7d_avg_cooler_temp_c"] = _shifted_rolling("avg_cooler_temp_c", 7)
    daily["rolling_7d_alcohol_fail_rate"] = _shifted_rolling("alcohol_fail_rate", 7)
    daily["rolling_7d_low_lactometer_rate"] = _shifted_rolling("low_lactometer_rate", 7)
    daily["rolling_7d_high_milk_temp_rate"] = _shifted_rolling("high_milk_temp_rate", 7)
    daily["rolling_14d_repeat_fault_farmer_share"] = _shifted_rolling("daily_repeat_fault_farmer_share", 7)
    daily["rolling_7d_transit_variance_litres"] = _shifted_rolling("transit_variance_litres", 7)

    vol_7d = _shifted_rolling("total_litres_collected", 7)
    vol_30d = _shifted_rolling("total_litres_collected", 30)
    daily["volume_ratio_7d_vs_30d"] = np.where(
        vol_30d > 0,
        vol_7d / vol_30d,
        np.nan,
    )

    if include_targets:
        combined_event_rate = (
            daily["daily_rejection_rate"].fillna(0.0)
            + daily["daily_spoilage_rate"].fillna(0.0)
            + daily["daily_spillage_rate"].fillna(0.0)
        )
        daily["target_high_loss"] = (
            (daily["daily_loss_rate"] >= 0.08) | (combined_event_rate >= 0.10)
        ).astype(int)
        daily["target_rejection"] = (daily["daily_rejection_rate"] >= 0.05).astype(int)
        daily["target_spoilage"] = (daily["daily_spoilage_rate"] >= 0.05).astype(int)
        daily["target_spillage"] = (daily["daily_spillage_rate"] >= 0.04).astype(int)

    daily["collection_date"] = daily["collection_date"].dt.strftime("%Y-%m-%d")
    daily["is_synthetic"] = True
    daily["data_source"] = "synthetic_demo_data"
    return daily


def build_centre_day_summary(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned collection records to Centre-Day KPI summary."""
    if cleaned_df.empty:
        return pd.DataFrame()
    df = cleaned_df.copy()
    summary = (
        df.groupby(["centre_id", "collection_date"], as_index=False)
        .agg(
            delivery_count=("record_id", "count"),
            total_litres_collected=("litres_collected", "sum"),
            total_litres_accepted=("litres_accepted", "sum"),
            total_loss_litres=("loss_litres", "sum"),
            rejection_events=("rejection_flag", "sum"),
            spoilage_events=("spoilage_flag", "sum"),
            spillage_events=("spillage_flag", "sum"),
            cooler_downtime_rate=("cooler_downtime_flag", "mean"),
        )
        .sort_values(["collection_date", "centre_id"])
        .reset_index(drop=True)
    )
    summary["loss_rate"] = np.where(
        summary["total_litres_collected"] > 0,
        (summary["total_loss_litres"] / summary["total_litres_collected"]).round(4),
        0.0,
    )
    return summary


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    cleaned_path = processed_dir / "cleaned_daily_collections.csv"

    cleaned_df = pd.read_csv(cleaned_path)
    features_df = build_route_day_features(cleaned_df, include_targets=True)
    out_path = processed_dir / "route_day_features.csv"
    features_df.to_csv(out_path, index=False)

    valid_rows = features_df.dropna(subset=["rolling_7d_loss_rate"])
    print(f"Saved route-day features -> {out_path}")
    print(
        f"Total route-days: {len(features_df)} | Model-ready (after day-1 shift): {len(valid_rows)}"
    )
    for col in TARGET_COLUMNS:
        print(f"  {col}: positive rate = {valid_rows[col].mean():.2%} ({int(valid_rows[col].sum())}/{len(valid_rows)})")


if __name__ == "__main__":
    main()
