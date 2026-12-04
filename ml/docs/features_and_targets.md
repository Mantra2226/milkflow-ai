# MilkFlow AI — Feature & Target Specification

> **Decision Grain:** Primary predictions are produced at **Route-Day** (`route_id`, `collection_date`), and aggregated to **Collection Centre-Day** (`centre_id`, `collection_date`) at inference time.  
> **Data Source Label:** `synthetic_demo_data`  
> **Leakage Guarantee:** Every historical metric for day $t$ is strictly lagged (`.shift(1)`) within `route_id` prior to rolling aggregation, so day $t$ outcomes never enter day $t$ predictions.

---

## 1. Prediction Targets (Day $t$ Outcomes)

All targets are computed per `(route_id, collection_date)` after aggregating delivery outcomes:

| Target | Formula / Threshold | Purpose |
|---|---|---|
| `target_high_loss` | `(daily_loss_rate >= 0.08)` OR `(daily_rejection_rate + daily_spoilage_rate + daily_spillage_rate >= 0.10)` | Primary binary risk target predicting elevated overall route loss risk for watchlist ranking. |
| `target_rejection` | `daily_rejection_rate >= 0.05` | Sub-target predicting quality-related milk rejection risk (`alcohol_test_fail`, `low_lactometer`, `high_temperature`). |
| `target_spoilage` | `daily_spoilage_rate >= 0.05` | Sub-target predicting cold-chain / souring spoilage risk (`cooler_downtime_flag`, elevated `cooler_temp_c`). |
| `target_spillage` | `daily_spillage_rate >= 0.04` | Sub-target predicting handling / transit spillage risk (`litres_collected - litres_received`). |

Where:
- `daily_loss_rate = total_loss_litres / total_litres_collected`
- `daily_rejection_rate`, `daily_spoilage_rate`, `daily_spillage_rate` are the daily means of the binary delivery flags per route.

---

## 2. Pre-Prediction Features (`FEATURE_COLUMNS` — 21 Features)

### 2.1 Lagged Historical Route & Quality Signals (Strictly $\le t - 1$ via `.shift(1)`)

| Feature | Window | Formula / Source | Missing Value Rule |
|---|---|---|---|
| `rolling_7d_loss_rate` | 7 days (`shift(1)`) | Mean of prior `daily_loss_rate` | Day-1 warm-up rows dropped in training; handled natively by XGBoost / median imputer at scoring. |
| `rolling_14d_loss_rate` | 14 days (`shift(1)`) | Mean of prior `daily_loss_rate` | Same as above; also serves as the heuristic baseline. |
| `rolling_7d_rejection_rate` | 7 days (`shift(1)`) | Mean of prior `daily_rejection_rate` | Native / median. |
| `rolling_7d_spoilage_rate` | 7 days (`shift(1)`) | Mean of prior `daily_spoilage_rate` | Native / median. |
| `rolling_7d_spillage_rate` | 7 days (`shift(1)`) | Mean of prior `daily_spillage_rate` | Native / median. |
| `rolling_7d_avg_delay_mins` | 7 days (`shift(1)`) | Mean of prior `avg_delay_mins` | Native / median. |
| `rolling_7d_cooler_downtime_rate` | 7 days (`shift(1)`) | Mean of prior `cooler_downtime_rate` | Native / median. |
| `rolling_7d_avg_cooler_temp_c` | 7 days (`shift(1)`) | Mean of prior `avg_cooler_temp_c` | Native / median. |
| `rolling_7d_alcohol_fail_rate` | 7 days (`shift(1)`) | Mean of prior `1 - alcohol_test_pass` | Native / median. |
| `rolling_7d_low_lactometer_rate` | 7 days (`shift(1)`) | Mean of prior share with `lactometer_reading < 1.026` | Native / median. |
| `rolling_7d_high_milk_temp_rate` | 7 days (`shift(1)`) | Mean of prior share with `milk_temp_c > 13.0` | Native / median. |
| `rolling_14d_repeat_fault_farmer_share` | 7d mean of lagged 14-delivery farmer fault share | Share of route suppliers with $\ge 2$ quality/rejection faults over their last 14 deliveries, shifted by 1 day (`shift(1)`) at route level | Native / median. |
| `rolling_7d_transit_variance_litres` | 7 days (`shift(1)`) | Mean of prior daily `sum(litres_loaded - litres_received)` | Native / median. |
| `volume_ratio_7d_vs_30d` | 7d / 30d (`shift(1)`) | `shifted_7d_mean(total_litres_collected) / shifted_30d_mean(total_litres_collected)` | `NaN` if 30d denominator is 0; handled natively / median. |

### 2.2 Static Route/Centre & Pre-Dispatch Context Features (Known Before Collection)

| Feature | Entity | Description | Assumption / Note |
|---|---|---|---|
| `day_of_week` | Calendar | Integer `0` (Mon) .. `6` (Sun) from `collection_date` | Deterministic from date. |
| `distance_km` | Route | Route length in km from `routes` reference table | Default `20.0` if reference omitted. |
| `expected_duration_mins` | Route | Scheduled transit time in minutes | Default `60` if reference omitted. |
| `capacity_litres` | Centre | Receiving centre chilling/bulking capacity in litres | Default `2000.0` if reference omitted. |
| `cooler_installed` | Centre | Binary (`1` mechanical cooler present, `0` unchilled satellite) | Default `1` if reference omitted. |
| `avg_ambient_temp_c` | Context | Daily mean ambient temperature (°C) | Treated as a pre-dispatch daily weather forecast proxy; missing values imputed in preprocessing. |
| `total_rainfall_mm` | Context | Daily rainfall indicator (mm) | Treated as a pre-dispatch daily weather forecast proxy; missing values default to `0.0`. |

---

## 3. Excluded Same-Day Outcome Columns (Never in `FEATURE_COLUMNS`)

To guarantee zero data leakage, the following same-day columns are **explicitly excluded** from `FEATURE_COLUMNS` and verified by `tests/test_pipeline.py`:
- `daily_loss_rate`, `daily_rejection_rate`, `daily_spoilage_rate`, `daily_spillage_rate`, `total_loss_litres`
- `avg_delay_mins`, `avg_route_duration_mins`, `avg_cooler_temp_c`, `cooler_downtime_rate`, `avg_milk_temp_c`, `alcohol_fail_rate`, `low_lactometer_rate`, `high_milk_temp_rate`, `transit_variance_litres`
- `target_high_loss`, `target_rejection`, `target_spoilage`, `target_spillage`
