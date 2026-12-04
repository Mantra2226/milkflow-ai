# MilkFlow AI — Data Dictionary & Schema Specification

> **Status:** Hackathon MVP v1.0 (Synthetic Demonstration Schema)  
> **Data Source Label:** `synthetic_demo_data` (`is_synthetic = True` on all generated records)  
> **Owner:** AI / Data Engineer (in coordination with Backend / Franklin)

---

## 1. Core Data Principles

1. **Strict Synthetic Labelling:** All prototype records are synthetic and explicitly labelled with `is_synthetic = True` and `data_source = "synthetic_demo_data"`. Synthetic data and metrics must never be presented as real cooperative data or validated real-world accuracy.
2. **No Personal Identifiable Information (PII):** Farmers, centres, and routes use synthetic codes (`FRM-0001`, `CTR-01`, `RT-01`) rather than real names, phone numbers, or national IDs.
3. **Zero Data Leakage:** Outcome/target columns (`rejection_flag`, `spoilage_flag`, `spillage_flag`, `loss_category`, `loss_litres`, `rejection_reason`) and post-delivery quantities (`litres_received`, `litres_accepted`) must **never** be used as same-day input features to predict day $t$ risk. Pre-prediction features for day $t$ are computed strictly from historical data ($\le t - 1$) or pre-dispatch context (e.g., route distance, weather forecast/context, scheduled capacity). See [features_and_targets.md](features_and_targets.md) for the full 21-feature & 4-target specification.

---

## 2. Reference Entities

### 2.1 `collection_centres` (`synthetic_collection_centres.csv`)

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `centre_id` | string | `CTR-XX` | `CTR-01` .. `CTR-06` | No | Identifier | Sequential synthetic IDs for 6 collection centres. |
| `centre_name` | string | Text | e.g., `Kieni North Centre` | No | Metadata | Synthetic Kenyan highland cooperative centre names (Nyeri / Kieni East inspired). |
| `location_label` | string | Text | Ward / zone label | No | Metadata | Synthetic sub-county/ward labels (e.g., `Kieni East - Zone A`). |
| `capacity_litres` | float | Litres (L) | `800` – `3500` | No | Feature (Static) | Assigned per centre based on cooperative scale tier. |
| `cooler_installed` | boolean | `True` / `False` | `True`, `False` | No | Feature (Static) | 5 centres have mechanical coolers (`True`); 1 smaller satellite centre relies on insulated cans / rapid dispatch (`False`). |
| `is_synthetic` | boolean | `True` | `True` | No | Metadata | Constant `True` to mark synthetic origin. |
| `data_source` | string | Text | `synthetic_demo_data` | No | Metadata | Constant `synthetic_demo_data`. |

### 2.2 `routes` (`synthetic_routes.csv`)

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `route_id` | string | `RT-XX` | `RT-01` .. `RT-10` | No | Identifier | Sequential synthetic IDs for 10 collection/transport routes. |
| `route_name` | string | Text | e.g., `Mweiga Ridge Loop` | No | Metadata | Synthetic descriptive route names. |
| `centre_id` | string | `CTR-XX` | Foreign key to `collection_centres` | No | Identifier | Maps each route to a primary collection centre. |
| `distance_km` | float | Kilometres (km) | `8.0` – `45.0` | No | Feature (Static) | Drawn uniformly/categorically across short feeder routes and longer rural highland routes. |
| `expected_duration_mins` | int | Minutes | `25` – `135` | No | Feature (Static) | Derived from `distance_km` and synthetic road grade (`~2.2–3.0 min/km`). |
| `is_synthetic` | boolean | `True` | `True` | No | Metadata | Constant `True`. |
| `data_source` | string | Text | `synthetic_demo_data` | No | Metadata | Constant `synthetic_demo_data`. |

### 2.3 `farmers` (`synthetic_farmers.csv`)

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `farmer_id` | string | `FRM-XXXX` | `FRM-0001` .. `FRM-0180` | No | Identifier | 180 sequential synthetic farmer identifiers. |
| `centre_id` | string | `CTR-XX` | Foreign key to `collection_centres` | No | Identifier | Assigned across the 6 centres proportionally to centre capacity. |
| `route_id` | string | `RT-XX` | Foreign key to `routes` | No | Identifier | Assigned to a route serving that farmer's centre. |
| `avg_daily_litres` | float | Litres (L) | `4.0` – `45.0` | No | Feature (Latent Profile) | Log-normal smallholder dairy production profile per farmer. |
| `is_synthetic` | boolean | `True` | `True` | No | Metadata | Constant `True`. |
| `data_source` | string | Text | `synthetic_demo_data` | No | Metadata | Constant `synthetic_demo_data`. |

---

## 3. Primary Operational Upload Table: `daily_collections` (`synthetic_daily_collections.csv`)

This is the flat operational CSV accepted by the MVP upload workflow (`POST /api/v1/uploads`).

### 3.1 Identifiers & Metadata

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `record_id` | string | `REC-XXXXXXXX` | Unique per row | No | Identifier | Deterministic sequential ID (`REC-00000001`, ...). |
| `collection_date` | date | `YYYY-MM-DD` | `2026-06-01` .. `2026-11-27` | No | Identifier / Time Index | 180 consecutive calendar days. |
| `session` | string | Enum | `AM`, `PM` | No | Feature / Key | Morning (`AM`, ~80% of volume) and evening (`PM`, ~20% of volume) milk collections due to higher AM participation and share. |
| `farmer_id` | string | `FRM-XXXX` | Foreign key to `farmers` | No | Identifier | Active delivering farmers sampled per day/session (~65–85% active per AM, ~40–55% per PM). |
| `centre_id` | string | `CTR-XX` | Foreign key to `collection_centres` | No | Identifier | Matched to farmer's assigned centre. |
| `route_id` | string | `RT-XX` | Foreign key to `routes` | No | Identifier | Matched to farmer's assigned route. |
| `is_synthetic` | boolean | `True` | `True` | No | Metadata | Constant `True` on every row. |
| `data_source` | string | Text | `synthetic_demo_data` | No | Metadata | Constant `synthetic_demo_data` on every row. |

### 3.2 Collection & Milk Movement Quantities

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `litres_collected` | float | Litres (L) | `1.0` – `80.0` | No | Feature (Same-day intake) | Farmer baseline `avg_daily_litres` split by AM/PM share + seasonal & daily Gaussian noise. |
| `litres_loaded` | float | Litres (L) | `0.0` – `litres_collected` | No | Outcome / Post-intake | Equals `litres_collected` minus any immediate farm-gate/centre handling spillage (`<= litres_collected`). |
| `litres_received` | float | Litres (L) | `0.0` – `litres_loaded` | No | Outcome / Post-transit | Equals `litres_loaded` minus transit spillage (`litres_loaded - litres_received >= 0`). Used for historical rolling transit variance features (`shift(1)`). |
| `litres_accepted` | float | Litres (L) | `0.0` – `litres_received` | No | Outcome / Post-QC | Equals `litres_received` minus rejected and spoiled litres (`0 <= litres_accepted <= litres_received`). |

### 3.3 Route & Timing

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `dispatch_time` | string | `HH:MM` (24h) | `06:00`–`10:30` (AM), `15:30`–`19:30` (PM) | No | Feature (Operational) | Scheduled session dispatch time + small operational jitter. |
| `delivery_time` | string | `HH:MM` (24h) | `dispatch_time` + `route_duration_mins` | No | Outcome / Post-transit | Computed from `dispatch_time` + `route_duration_mins`. |
| `route_duration_mins` | int | Minutes | `15` – `240` | No | Outcome / Post-transit | `expected_duration_mins + delay_mins`. Historical values (`shift(1)`) drive route risk features. |
| `delay_mins` | int | Minutes | `0` – `120` | No | Outcome / Post-transit | Driven by route-specific delay propensity, rainfall, and random congestion/mechanical events (with multi-day persistence for chronic routes). |

### 3.4 Quality & Cooling Measurements

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `milk_temp_c` | float | °C | Schema `[0.0, 45.0]`; Observed `[3.0, 23.0]` | No | Feature / QC Signal | Influenced by `ambient_temp_c`, `cooler_temp_c`, `delay_mins`, and session (`PM` slightly warmer if unchilled). |
| `cooler_temp_c` | float | °C | Schema `[0.0, 35.0]`; Observed `[2.2, 20.0]` | No | Feature / Equipment Signal | Normal chilled range `2.2–6.0°C`; spikes to `7.5–21.0°C` during `cooler_downtime_flag == 1`; `7.5–13.5°C` at `CTR-06` (insulated holding cans, no mechanical cooler). |
| `cooler_downtime_flag` | int | Binary (`0`/`1`) | `0`, `1` | No | Feature / Equipment Signal | Markov-like multi-day downtime episodes concentrated on higher-risk centres so rolling downtime features carry signal. |
| `lactometer_reading` | float | Specific gravity | Schema `[1.010, 1.040]`; Observed `[1.019, 1.034]` | No | Feature / QC Signal | Normal milk `1.0255–1.034`; adulteration/watered milk anomalies (`1.019–1.0255`) concentrated during multi-day farmer hygiene/quality flare episodes. |
| `alcohol_test_pass` | int | Binary (`0`/`1`) | `0` (Fail), `1` (Pass) | No | Feature / QC Signal | Probability of failing (`0`) increases sharply with `milk_temp_c > 12°C`, long `delay_mins`, and farmer quality drift. |

### 3.5 Weather / Context

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `ambient_temp_c` | float | °C | `12.0` – `32.0` | No | Feature (Context) | Smooth seasonal wave + daily noise; `AM` cooler than `PM`. |
| `rainfall_mm` | float | Millimetres (mm) | `0.0` – `60.0` | No | Feature (Context) | Zero-inflated exponential/gamma rainfall simulating dry days vs. heavy highland rain events that slow routes and raise spillage. |

### 3.6 Outcome / Target Columns (Strictly Separated from Input Features)

| Column | Type | Unit / Format | Valid Range / Values | Nullable | Role | Synthetic Generation Logic |
|---|---|---|---|---|---|---|
| `rejection_flag` | int | Binary (`0`/`1`) | `0`, `1` | No | **Target** | Triggered stochastically when `alcohol_test_pass == 0`, abnormal `lactometer_reading`, or high `milk_temp_c` + centre quality drift. |
| `spoilage_flag` | int | Binary (`0`/`1`) | `0`, `1` | No | **Target** | Triggered stochastically by `cooler_downtime_flag == 1`, `cooler_temp_c > 6.5°C`, high `ambient_temp_c`, and extended `delay_mins`. |
| `spillage_flag` | int | Binary (`0`/`1`) | `0`, `1` | No | **Target** | Triggered stochastically when `litres_collected - litres_received > 0.25 L`, driven by rough routes, heavy `rainfall_mm`, and high load ratios. |
| `loss_category` | string | Enum | `none`, `rejection`, `spoilage`, `spillage` | No | **Target** | Primary loss cause for the record (`spoilage` / `rejection` take precedence if full lot lost, otherwise `spillage`, else `none`). |
| `loss_litres` | float | Litres (L) | `0.0` – `litres_collected` | No | **Target** | Exact physical loss: `litres_collected - litres_accepted` (sum of spilled + spoiled/rejected litres). |
| `rejection_reason` | string | Enum / Text | `none`, `alcohol_test_fail`, `high_temperature`, `low_lactometer`, `souring_spoilage`, `transit_spillage` | No | **Target Metadata** | Human-readable reason aligned with `loss_category` and underlying quality/equipment failure. |

---

## 4. Messy Test Sample (`synthetic_sample_messy_upload.csv`)

A ~200-row sample derived from the synthetic dataset with deliberate, realistic data quality defects injected to verify the validation and cleaning pipeline:
- Negative or missing `litres_collected`
- Out-of-bounds `milk_temp_c` (e.g., `-6.0°C` or `88.0°C`) or `lactometer_reading` (`0.85`)
- Empty `route_id` or unparseable `collection_date` (`2026/99/99`)
- Duplicate `record_id` within the upload
- Unknown `centre_id` (`CTR-99`) failing referential integrity
- `loss_litres` reconciliation mismatch and `loss_category` vs. flag contradiction
- Inconsistent ID casing/whitespace (e.g., `"  ctr-01 "`) and missing `ambient_temp_c` — **auto-cleaned / imputed** rather than rejected.
