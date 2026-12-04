"""
Data cleaning, standardisation, and Pydantic validation pipeline for MilkFlow AI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.pipeline.schemas import (
    CollectionRecordSchema,
    DateRange,
    UploadValidationSummary,
    ValidationIssue,
)

REQUIRED_INPUT_COLUMNS = {
    "record_id",
    "collection_date",
    "session",
    "farmer_id",
    "centre_id",
    "route_id",
    "litres_collected",
    "litres_loaded",
    "litres_received",
    "dispatch_time",
    "delivery_time",
    "route_duration_mins",
    "delay_mins",
    "milk_temp_c",
    "cooler_temp_c",
    "cooler_downtime_flag",
    "lactometer_reading",
    "alcohol_test_pass",
}

ID_COLUMNS = ["record_id", "farmer_id", "centre_id", "route_id", "session"]
OPTIONAL_OUTCOME_COLUMNS = [
    "litres_accepted",
    "rejection_flag",
    "spoilage_flag",
    "spillage_flag",
    "loss_category",
    "loss_litres",
    "rejection_reason",
]


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if pd.isna(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def _load_reference_sets(
    centres_df: pd.DataFrame | None,
    routes_df: pd.DataFrame | None,
    farmers_df: pd.DataFrame | None,
    raw_dir: Path | None,
) -> tuple[set[str], dict[str, str], set[str]]:
    """Build valid centre/route/farmer lookup sets from DataFrames or raw CSVs."""
    if raw_dir is None:
        raw_dir = Path(__file__).resolve().parents[2] / "data" / "raw"

    if centres_df is None and (raw_dir / "synthetic_collection_centres.csv").exists():
        centres_df = pd.read_csv(raw_dir / "synthetic_collection_centres.csv")
    if routes_df is None and (raw_dir / "synthetic_routes.csv").exists():
        routes_df = pd.read_csv(raw_dir / "synthetic_routes.csv")
    if farmers_df is None and (raw_dir / "synthetic_farmers.csv").exists():
        farmers_df = pd.read_csv(raw_dir / "synthetic_farmers.csv")

    valid_centres: set[str] = (
        set(centres_df["centre_id"].astype(str).str.strip().str.upper())
        if centres_df is not None and not centres_df.empty
        else set()
    )
    route_to_centre: dict[str, str] = (
        {
            str(r["route_id"]).strip().upper(): str(r["centre_id"]).strip().upper()
            for r in routes_df.to_dict("records")
        }
        if routes_df is not None and not routes_df.empty
        else {}
    )
    valid_farmers: set[str] = (
        set(farmers_df["farmer_id"].astype(str).str.strip().str.upper())
        if farmers_df is not None and not farmers_df.empty
        else set()
    )
    return valid_centres, route_to_centre, valid_farmers


def validate_and_clean_dataframe(
    df: pd.DataFrame,
    centres_df: pd.DataFrame | None = None,
    routes_df: pd.DataFrame | None = None,
    farmers_df: pd.DataFrame | None = None,
    raw_dir: Path | None = None,
    enforce_referential_integrity: bool = True,
) -> tuple[pd.DataFrame, UploadValidationSummary]:
    """
    Validate, clean, and standardise a raw daily_collections DataFrame.

    Returns:
        cleaned_df: Accepted, validated rows with standardised types and
            derived `transit_variance_litres`.
        summary: UploadValidationSummary matching the backend API contract.
    """
    if df.empty:
        summary = UploadValidationSummary(
            status="failed",
            records_received=0,
            records_accepted=0,
            records_rejected=0,
            records_cleaned=0,
            date_range=DateRange(),
            validation_issues=[],
        )
        return df.copy(), summary

    work_df = df.copy()
    work_df.columns = [str(c).strip().lower() for c in work_df.columns]

    missing_cols = sorted(REQUIRED_INPUT_COLUMNS - set(work_df.columns))
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {missing_cols}")

    issues: list[ValidationIssue] = []
    cleaned_rows: set[int] = set()

    # 1. Standardise string IDs and track auto-cleaned rows
    for col in ID_COLUMNS:
        series = work_df[col]
        for idx, raw_val in series.items():
            if _is_missing(raw_val):
                continue
            raw_str = str(raw_val)
            norm_str = raw_str.strip().upper()
            if raw_str != norm_str:
                cleaned_rows.add(int(idx))
                issues.append(
                    ValidationIssue(
                        row_index=int(idx),
                        record_id=str(work_df.loc[idx, "record_id"]).strip().upper()
                        if not _is_missing(work_df.loc[idx, "record_id"])
                        else None,
                        field=col,
                        severity="warning_cleaned",
                        message=f"Trimmed whitespace/normalised casing '{raw_str}' -> '{norm_str}'",
                    )
                )
            work_df.at[idx, col] = norm_str

    # 2. Impute missing non-critical contextual weather features
    if "ambient_temp_c" not in work_df.columns:
        work_df["ambient_temp_c"] = np.nan
    work_df["ambient_temp_missing"] = work_df["ambient_temp_c"].isna().astype(int)
    ambient_num = pd.to_numeric(work_df["ambient_temp_c"], errors="coerce")
    overall_ambient_median = float(ambient_num.median()) if ambient_num.notna().any() else 21.5

    if ambient_num.isna().any():
        date_medians = ambient_num.groupby(work_df["collection_date"]).transform("median")
        filled_ambient = ambient_num.fillna(date_medians).fillna(overall_ambient_median)
        for idx in work_df.index[ambient_num.isna()]:
            cleaned_rows.add(int(idx))
            issues.append(
                ValidationIssue(
                    row_index=int(idx),
                    record_id=str(work_df.loc[idx, "record_id"])
                    if not _is_missing(work_df.loc[idx, "record_id"])
                    else None,
                    field="ambient_temp_c",
                    severity="warning_cleaned",
                    message=f"Imputed missing ambient_temp_c with {round(float(filled_ambient.loc[idx]), 2)} C",
                )
            )
        work_df["ambient_temp_c"] = filled_ambient.round(2)

    if "rainfall_mm" not in work_df.columns:
        work_df["rainfall_mm"] = 0.0
    else:
        rain_num = pd.to_numeric(work_df["rainfall_mm"], errors="coerce")
        if rain_num.isna().any():
            for idx in work_df.index[rain_num.isna()]:
                cleaned_rows.add(int(idx))
                issues.append(
                    ValidationIssue(
                        row_index=int(idx),
                        record_id=str(work_df.loc[idx, "record_id"])
                        if not _is_missing(work_df.loc[idx, "record_id"])
                        else None,
                        field="rainfall_mm",
                        severity="warning_cleaned",
                        message="Imputed missing rainfall_mm with 0.0 mm",
                    )
                )
            work_df["rainfall_mm"] = rain_num.fillna(0.0)

    # Ensure optional metadata defaults
    if "is_synthetic" not in work_df.columns:
        work_df["is_synthetic"] = True
    if "data_source" not in work_df.columns:
        work_df["data_source"] = "synthetic_demo_data"

    # 3. Validate row-by-row with Pydantic CollectionRecordSchema + uniqueness + referential integrity
    valid_centres, route_to_centre, valid_farmers = (
        _load_reference_sets(centres_df, routes_df, farmers_df, raw_dir)
        if enforce_referential_integrity
        else (set(), {}, set())
    )
    seen_record_ids: set[str] = set()
    accepted_records: list[dict[str, Any]] = []
    rejected_count = 0

    for idx, row in work_df.iterrows():
        payload = row.to_dict()
        # Convert pandas NaNs to None for clean Pydantic validation
        for k, v in list(payload.items()):
            if _is_missing(v):
                payload[k] = None
        # Restore defaults for metadata if null
        if payload.get("is_synthetic") is None:
            payload["is_synthetic"] = True
        if payload.get("data_source") is None:
            payload["data_source"] = "synthetic_demo_data"

        try:
            validated = CollectionRecordSchema(**payload)

            # Check batch duplicate record_id
            if validated.record_id in seen_record_ids:
                rejected_count += 1
                issues.append(
                    ValidationIssue(
                        row_index=int(idx),
                        record_id=validated.record_id,
                        field="record_id",
                        severity="error",
                        message=f"Duplicate record_id '{validated.record_id}' in upload",
                    )
                )
                continue

            # Referential integrity checks (when reference sets are available)
            ref_err: tuple[str, str] | None = None
            if valid_centres and validated.centre_id not in valid_centres:
                ref_err = ("centre_id", f"Unknown centre_id '{validated.centre_id}'")
            elif route_to_centre:
                if validated.route_id not in route_to_centre:
                    ref_err = ("route_id", f"Unknown route_id '{validated.route_id}'")
                elif route_to_centre[validated.route_id] != validated.centre_id:
                    ref_err = (
                        "route_id",
                        f"route_id '{validated.route_id}' belongs to '{route_to_centre[validated.route_id]}', not '{validated.centre_id}'",
                    )
            if ref_err is None and valid_farmers and validated.farmer_id not in valid_farmers:
                ref_err = ("farmer_id", f"Unknown farmer_id '{validated.farmer_id}'")

            if ref_err is not None:
                rejected_count += 1
                issues.append(
                    ValidationIssue(
                        row_index=int(idx),
                        record_id=validated.record_id,
                        field=ref_err[0],
                        severity="error",
                        message=ref_err[1],
                    )
                )
                continue

            seen_record_ids.add(validated.record_id)
            rec_dict = validated.model_dump()
            rec_dict["collection_date"] = validated.collection_date.isoformat()
            rec_dict["ambient_temp_missing"] = int(row["ambient_temp_missing"])
            accepted_records.append(rec_dict)
        except ValidationError as exc:
            rejected_count += 1
            first_err = exc.errors()[0]
            err_field = ".".join(str(part) for part in first_err.get("loc", [])) or "row"
            issues.append(
                ValidationIssue(
                    row_index=int(idx),
                    record_id=payload.get("record_id"),
                    field=err_field,
                    severity="error",
                    message=first_err.get("msg", "Validation error"),
                )
            )

    cleaned_df = pd.DataFrame(accepted_records)
    if not cleaned_df.empty:
        cleaned_df["transit_variance_litres"] = (
            (cleaned_df["litres_loaded"] - cleaned_df["litres_received"])
            .clip(lower=0.0)
            .round(2)
        )
        date_start = str(cleaned_df["collection_date"].min())
        date_end = str(cleaned_df["collection_date"].max())
        data_source = str(cleaned_df["data_source"].iloc[0])
        is_synthetic = bool(cleaned_df["is_synthetic"].all())
    else:
        date_start = None
        date_end = None
        data_source = "synthetic_demo_data"
        is_synthetic = True

    status = "completed"
    if rejected_count > 0 or len(cleaned_rows) > 0:
        status = "completed_with_warnings"
    if len(accepted_records) == 0:
        status = "failed"

    summary = UploadValidationSummary(
        status=status,
        data_source=data_source,
        is_synthetic=is_synthetic,
        records_received=len(df),
        records_accepted=len(accepted_records),
        records_rejected=rejected_count,
        records_cleaned=len(cleaned_rows),
        date_range=DateRange(start=date_start, end=date_end),
        validation_issues=issues,
    )
    return cleaned_df, summary


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Process full clean synthetic dataset
    raw_df = pd.read_csv(raw_dir / "synthetic_daily_collections.csv")
    cleaned_df, summary = validate_and_clean_dataframe(raw_df)
    out_path = processed_dir / "cleaned_daily_collections.csv"
    cleaned_df.to_csv(out_path, index=False)

    print(f"Processed full dataset -> {out_path}")
    print(
        f"Summary: status={summary.status}, received={summary.records_received}, "
        f"accepted={summary.records_accepted}, rejected={summary.records_rejected}, "
        f"cleaned={summary.records_cleaned}, date_range={summary.date_range.start}..{summary.date_range.end}"
    )

    # 2. Verify messy upload handling
    messy_df = pd.read_csv(raw_dir / "synthetic_sample_messy_upload.csv")
    _, messy_summary = validate_and_clean_dataframe(messy_df)
    print("\nMessy upload validation summary:")
    print(
        f"status={messy_summary.status}, received={messy_summary.records_received}, "
        f"accepted={messy_summary.records_accepted}, rejected={messy_summary.records_rejected}, "
        f"cleaned={messy_summary.records_cleaned}"
    )
    for issue in messy_summary.validation_issues[:10]:
        print(f"  - row={issue.row_index} [{issue.severity}] {issue.field}: {issue.message}")


if __name__ == "__main__":
    main()
