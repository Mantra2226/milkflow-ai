"""
Pydantic v2 validation schemas for MilkFlow AI CSV ingestion and validation reporting.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class CollectionRecordSchema(BaseModel):
    """Validates a single cleaned row of `daily_collections`."""

    record_id: str = Field(min_length=1)
    collection_date: date
    session: Literal["AM", "PM"]
    farmer_id: str = Field(min_length=1)
    centre_id: str = Field(min_length=1)
    route_id: str = Field(min_length=1)

    litres_collected: float = Field(gt=0.0, le=500.0)
    litres_loaded: float = Field(ge=0.0)
    litres_received: float = Field(ge=0.0)
    litres_accepted: float | None = Field(default=None, ge=0.0)

    dispatch_time: str = Field(min_length=4)
    delivery_time: str = Field(min_length=4)
    route_duration_mins: int = Field(ge=1, le=600)
    delay_mins: int = Field(ge=0, le=360)

    milk_temp_c: float = Field(ge=0.0, le=45.0)
    cooler_temp_c: float = Field(ge=0.0, le=35.0)
    cooler_downtime_flag: Literal[0, 1]
    lactometer_reading: float = Field(ge=1.010, le=1.040)
    alcohol_test_pass: Literal[0, 1]

    ambient_temp_c: float | None = Field(default=None, ge=5.0, le=45.0)
    rainfall_mm: float = Field(default=0.0, ge=0.0, le=300.0)

    # Outcome / target fields (optional for forward scoring mode)
    rejection_flag: Literal[0, 1] | None = None
    spoilage_flag: Literal[0, 1] | None = None
    spillage_flag: Literal[0, 1] | None = None
    loss_category: Literal["none", "rejection", "spoilage", "spillage"] | None = None
    loss_litres: float | None = Field(default=None, ge=0.0)
    rejection_reason: str | None = None

    is_synthetic: bool = True
    data_source: str = "synthetic_demo_data"

    @field_validator("record_id", "farmer_id", "centre_id", "route_id")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned or cleaned in {"NAN", "NONE", "NULL"}:
            raise ValueError("Identifier cannot be empty or null")
        return cleaned

    @model_validator(mode="after")
    def _check_physical_bounds(self) -> "CollectionRecordSchema":
        if self.litres_loaded > self.litres_collected + 1e-6:
            raise ValueError(
                f"litres_loaded ({self.litres_loaded}) cannot exceed litres_collected ({self.litres_collected})"
            )
        if self.litres_received > self.litres_loaded + 1e-6:
            raise ValueError(
                f"litres_received ({self.litres_received}) cannot exceed litres_loaded ({self.litres_loaded})"
            )
        if self.litres_accepted is not None and self.litres_accepted > self.litres_received + 1e-6:
            raise ValueError(
                f"litres_accepted ({self.litres_accepted}) cannot exceed litres_received ({self.litres_received})"
            )
        if self.loss_litres is not None and self.loss_litres > self.litres_collected + 1e-6:
            raise ValueError(
                f"loss_litres ({self.loss_litres}) cannot exceed litres_collected ({self.litres_collected})"
            )
        if self.litres_accepted is not None and self.loss_litres is not None:
            expected_loss = self.litres_collected - self.litres_accepted
            if abs(self.loss_litres - expected_loss) > 0.05:
                raise ValueError(
                    f"loss_litres ({self.loss_litres}) must equal litres_collected - litres_accepted ({expected_loss:.2f})"
                )
        if self.loss_category is not None:
            if self.loss_category == "none":
                if (
                    self.rejection_flag == 1
                    or self.spoilage_flag == 1
                    or self.spillage_flag == 1
                ):
                    raise ValueError(
                        "loss_category='none' is inconsistent with active rejection/spoilage/spillage flags"
                    )
                if self.loss_litres is not None and self.loss_litres > 0.05:
                    raise ValueError(
                        f"loss_category='none' cannot have loss_litres={self.loss_litres} > 0.05"
                    )
            elif self.loss_category == "rejection" and self.rejection_flag == 0:
                raise ValueError("loss_category='rejection' requires rejection_flag=1")
            elif self.loss_category == "spoilage" and self.spoilage_flag == 0:
                raise ValueError("loss_category='spoilage' requires spoilage_flag=1")
            elif self.loss_category == "spillage" and self.spillage_flag == 0:
                raise ValueError("loss_category='spillage' requires spillage_flag=1")
        return self


class ValidationIssue(BaseModel):
    """Single row-level validation or auto-cleaning issue."""

    row_index: int
    record_id: str | None = None
    field: str
    severity: Literal["error", "warning_cleaned"]
    message: str


class DateRange(BaseModel):
    start: str | None = None
    end: str | None = None


class UploadValidationSummary(BaseModel):
    """Structured summary matching GET /api/v1/uploads/{id} contract."""

    status: Literal["completed", "completed_with_warnings", "failed"]
    data_source: str = "synthetic_demo_data"
    is_synthetic: bool = True
    records_received: int
    records_accepted: int
    records_rejected: int
    records_cleaned: int
    date_range: DateRange
    validation_issues: list[ValidationIssue] = Field(default_factory=list)


class RiskDriverSchema(BaseModel):
    """Single SHAP feature attribution driver."""

    feature: str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]
    summary: str


class RecommendedActionSchema(BaseModel):
    """Rule-guided preventive action linked to a risk driver."""

    action_code: str
    priority: Literal["high", "medium", "low"]
    action_text: str
    linked_driver: str


class RiskItemSchema(BaseModel):
    """Single watchlist item for a route or collection centre."""

    risk_id: str
    entity_type: Literal["route", "centre"]
    entity_id: str
    entity_name: str
    centre_id: str
    centre_name: str
    date: str
    risk_score: int = Field(ge=0, le=100)
    risk_level: Literal["Low", "Medium", "High"]
    predicted_probability: float = Field(ge=0.0, le=1.0)
    predicted_loss_types: list[str] = Field(default_factory=list)
    is_anomaly: bool
    anomaly_score: float
    drivers: list[RiskDriverSchema] = Field(default_factory=list)
    recommended_actions: list[RecommendedActionSchema] = Field(default_factory=list)


class RiskWatchlistResponseSchema(BaseModel):
    """Response payload matching GET /api/v1/risks contract."""

    as_of_date: str | None = None
    model_version: str
    data_source: str = "synthetic_demo_data"
    is_synthetic: bool = True
    validation_summary: UploadValidationSummary | None = None
    items: list[RiskItemSchema] = Field(default_factory=list)
