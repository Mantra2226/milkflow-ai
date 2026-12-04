# MilkFlow AI — Backend & AI Data Contract

> **Purpose:** Shared schema & JSON contract between **AI / Data** (`src/pipeline`, `src/service`) and **Backend** (Franklin — FastAPI + PostgreSQL).  
> **Data Source Notice:** All prototype payloads carry `data_source: "synthetic_demo_data"` and `is_synthetic: true`.

---

## 1. CSV Upload Contract (`POST /api/v1/uploads`)

### Required CSV Columns
The uploaded CSV (`daily_collections` format) must contain the following required columns (case-insensitive header normalisation supported, exact snake_case recommended). Outcome columns may be omitted in forward scoring mode:

```text
record_id, collection_date, session, farmer_id, centre_id, route_id,
litres_collected, litres_loaded, litres_received,
dispatch_time, delivery_time, route_duration_mins, delay_mins,
milk_temp_c, cooler_temp_c, cooler_downtime_flag, lactometer_reading, alcohol_test_pass
```

Optional contextual, outcome, and metadata columns:

```text
ambient_temp_c, rainfall_mm,
litres_accepted, rejection_flag, spoilage_flag, spillage_flag, loss_category, loss_litres, rejection_reason,
is_synthetic, data_source
```

### Validation Rules Enforced by `validate_and_clean_dataframe`
- Trims whitespace and uppercases string IDs (`record_id`, `farmer_id`, `centre_id`, `route_id`, `session`), logged as `warning_cleaned`.
- Imputes missing `ambient_temp_c` (date median fallback) and `rainfall_mm` (`0.0`), logged as `warning_cleaned`.
- Rejects rows with `severity="error"` for:
  - Missing/out-of-range values (`litres_collected <= 0`, `milk_temp_c` outside `[0, 45]`, invalid dates, etc.)
  - Physical violations (`litres_loaded > litres_collected`, `litres_received > litres_loaded`, `litres_accepted > litres_received`)
  - Loss reconciliation mismatches (`|loss_litres - (litres_collected - litres_accepted)| > 0.05`)
  - Flag vs. `loss_category` contradictions
  - Duplicate `record_id` within an upload
  - Unknown `centre_id`, `route_id`, `farmer_id`, or `route_id` mapped to the wrong `centre_id` (when reference DataFrames or CSVs are supplied).

---

## 2. Upload Validation Summary (`GET /api/v1/uploads/{id}`)

Response payload produced by `validate_and_clean_dataframe`:

```json
{
  "upload_id": "upl_20261202_001",
  "status": "completed_with_warnings",
  "data_source": "synthetic_demo_data",
  "is_synthetic": true,
  "records_received": 200,
  "records_accepted": 189,
  "records_rejected": 11,
  "records_cleaned": 10,
  "date_range": {
    "start": "2026-11-24",
    "end": "2026-11-27"
  },
  "validation_issues": [
    {
      "row_index": 5,
      "record_id": "REC-00038685",
      "field": "litres_collected",
      "severity": "error",
      "message": "Input should be greater than 0"
    },
    {
      "row_index": 2,
      "record_id": "REC-00038682",
      "field": "centre_id",
      "severity": "warning_cleaned",
      "message": "Trimmed whitespace/normalised casing '  ctr-03 ' -> 'CTR-03'"
    }
  ]
}
```

---

## 3. Risk Scoring & Watchlist Contract (`GET /api/v1/risks` & `GET /api/v1/risks/{id}`)

### List Response (`GET /api/v1/risks?entity_type=all&date=2026-11-27`)
`score_collections_dataframe` supports `entity_type` in `{"route", "centre", "all"}` (default `"all"`) and validates all responses against `RiskWatchlistResponseSchema`. `validation_summary` is omitted by default unless `include_validation_summary=True` is passed.

```json
{
  "as_of_date": "2026-11-27",
  "model_version": "xgb-risk-v1.1.0",
  "data_source": "synthetic_demo_data",
  "is_synthetic": true,
  "items": [
    {
      "risk_id": "RSK-RT-04-20261127",
      "entity_type": "route",
      "entity_id": "RT-04",
      "entity_name": "Mweiga Highland Spur",
      "centre_id": "CTR-02",
      "centre_name": "Mweiga Chilling Hub",
      "date": "2026-11-27",
      "risk_score": 64,
      "risk_level": "High",
      "predicted_probability": 0.6412,
      "predicted_loss_types": ["spoilage", "rejection"],
      "is_anomaly": true,
      "anomaly_score": -0.064,
      "drivers": [
        {
          "feature": "rolling_7d_cooler_downtime_rate",
          "shap_value": 0.52,
          "direction": "increases_risk",
          "summary": "Receiving centre cooler downtime occurred on 43% of recent sessions"
        }
      ],
      "recommended_actions": [
        {
          "action_code": "INSPECT_COOLER",
          "priority": "high",
          "action_text": "Inspect collection centre cooling unit, compressor seals, and backup power before next collection.",
          "linked_driver": "rolling_7d_cooler_downtime_rate"
        }
      ]
    }
  ]
}
```

### Calibrated Risk Level Thresholds
Predicted probabilities are Platt-calibrated on the chronological validation period (~22% base positive rate for route-day high loss):
- `Low`: `risk_score < 25` (`predicted_probability < 0.25`)
- `Medium`: `25 <= risk_score < 55` (`0.25 <= predicted_probability < 0.55`)
- `High`: `risk_score >= 55` (`predicted_probability >= 0.55`)

---

## 4. Direct Python Integration for Backend (Franklin)

Franklin's FastAPI backend can pass PostgreSQL query DataFrames directly into the ML pipeline without relying on CSV files on disk:

```python
from src.pipeline.preprocess import validate_and_clean_dataframe
from src.service.inference import score_collections_dataframe

# 1. On CSV upload (POST /api/v1/uploads):
cleaned_df, summary = validate_and_clean_dataframe(
    uploaded_df,
    centres_df=db_centres_df,
    routes_df=db_routes_df,
    farmers_df=db_farmers_df,
)

# 2. On risk scoring (GET /api/v1/risks):
risk_payload = score_collections_dataframe(
    collections_df,
    as_of_date="2026-11-27",
    entity_type="all",  # "route", "centre", or "all"
    centres_df=db_centres_df,
    routes_df=db_routes_df,
    farmers_df=db_farmers_df,
)
```

---

## 5. Backend Sign-Off Checklist (Franklin)
- [ ] Confirm `daily_collections` CSV column names match PostgreSQL ingestion tables.
- [ ] Confirm `GET /api/v1/risks` supports `entity_type` (`route` / `centre` / `all`) and calibrated thresholds (`<25`, `25–54`, `>=55`).
- [ ] Confirm integration mode: direct Python module import (`score_collections_dataframe`) vs. dedicated ML microservice.
- [ ] Confirm UI displays `"Synthetic demonstration data"` alongside all scores and summaries.

### Guardrail Note for Backend / UI
`risk_score` is a **prioritisation aid**, never an automated rejection or payment penalty trigger.
