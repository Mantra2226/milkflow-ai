
# MilkFlow AI — AI / Data Engineering Implementation Plan

> **Owner:** AI / Data Engineer  
> **Primary Ticket:** `#29 Wednesday — Synthetic Dataset and ML Pipeline Foundation`  
> **Target Stack:** Python 3.10+, Pandas, NumPy, Pydantic, Scikit-learn, **XGBoost**, **SHAP**, FastAPI (for serving/integration with Franklin)

---

## 1. Can We Use XGBoost? (Short Answer: Yes — It Is Ideal)

**XGBoost is the strongest choice for MilkFlow AI's risk prediction model.** Here is why:
1. **Explicitly aligned with the brief:** Section 7A and Section 9 recommend Scikit-learn + XGBoost/LightGBM.
2. **Best-in-class on tabular operational data:** Dairy collection logs (volumes, temperatures, route durations, rolling rejection rates, equipment downtime) are structured tabular data with non-linear interactions (e.g., *high ambient temp + long route duration + cooler downtime = high spoilage*).
3. **Native SHAP Explainability (`TreeExplainer`):** XGBoost works seamlessly with `shap.TreeExplainer`, which computes exact, fast per-prediction feature attributions. This directly powers the **Explainable Insights** and **Action Recommendations** screens.
4. **Handles real-world messiness:** Supports missing values natively and handles class imbalance (losses are typically 3%–12% of deliveries) via `scale_pos_weight`.
5. **Fast iteration:** Trains in seconds on 10k–50k synthetic rows, making it ideal for a 72-hour sprint.

> **Important Guardrail:** Always benchmark XGBoost against a **simple baseline** (e.g., rolling 14-day historical loss rate or Logistic Regression) on a **chronological (time-based) train/test split** so we can honestly show judges that ML outperforms a naive rule and has zero temporal leakage.

---

## 2. Recommended Repository Structure (AI / Data Module)

```text
MilkFlow/
├── goals.md
├── implementation_plan.md
├── docs/
│   ├── data_dictionary.md         # Deliverable 2: Schema, units, generation logic
│   └── api_data_contract.md       # Deliverable 8: Shared contract with Franklin
├── data/
│   ├── raw/                       # Generated synthetic CSVs (labelled synthetic)
│   └── processed/                 # Cleaned & feature-engineered datasets
├── src/
│   ├── data_gen/
│   │   └── generate_synthetic_data.py   # Deliverable 1: Reproducible generator
│   ├── pipeline/
│   │   ├── schemas.py             # Pydantic validation schemas
│   │   ├── preprocess.py          # Deliverable 3: Cleaning & validation
│   │   └── features.py            # Deliverable 4: Leakage-free feature engineering
│   ├── models/
│   │   ├── train.py               # Deliverable 5: Baseline + XGBoost training & eval
│   │   ├── anomaly.py             # Isolation Forest / Z-score anomaly detector
│   │   ├── explain.py             # SHAP TreeExplainer + human-readable driver mapper
│   │   └── recommend.py           # Rule-guided driver -> action recommendation engine
│   └── service/
│       └── inference.py           # Clean Python interface for Franklin's FastAPI backend
├── artifacts/                     # Saved model (.json/.joblib), metrics, SHAP metadata
├── tests/
│   └── test_pipeline.py           # Unit tests for schema, leakage, and inference
└── requirements.txt
```

---

## 3. Step-by-Step Implementation Plan

### Step 1: Define Schema, Data Dictionary & Sync with Franklin (Hours 0–2)
**Goal:** Lock down the exact columns and types before writing generation or backend code.

1. Define a **unified flat CSV upload template** (for the MVP CSV upload screen) *and* normalized relational tables matching Section 9 of the brief:
   - `collection_centres`: `centre_id`, `centre_name`, `location_label`, `capacity_litres`, `cooler_installed`
   - `routes`: `route_id`, `route_name`, `centre_id`, `distance_km`, `expected_duration_mins`
   - `farmers`: `farmer_id` (synthetic, e.g., `FRM-0001`), `centre_id`, `route_id`
   - `daily_collections` (the primary CSV upload file):
     - Identifiers: `record_id`, `collection_date`, `session` (`AM`/`PM`), `farmer_id`, `centre_id`, `route_id`, `data_source` (`synthetic_demo_data`)
     - Collection & movement: `litres_collected`, `litres_loaded`, `litres_received`, `litres_accepted`
     - Operational & route: `dispatch_time`, `delivery_time`, `route_duration_mins`, `delay_mins`
     - Quality & cooling: `milk_temp_c`, `cooler_temp_c`, `cooler_downtime_flag`, `lactometer_reading`, `alcohol_test_pass`
     - Context: `ambient_temp_c`, `rainfall_mm`
     - **Outcome / Target columns (strictly separated from features):** `rejection_flag`, `spoilage_flag`, `spillage_flag`, `loss_category` (`none`/`rejection`/`spoilage`/`spillage`), `loss_litres`, `rejection_reason`
2. Write `docs/data_dictionary.md` documenting every field's type, unit, valid range, and role (`ID`, `Feature`, `Target`, `Metadata`).
3. Share `docs/api_data_contract.md` with **Franklin** so his PostgreSQL models and `POST /api/v1/uploads` endpoint match our exact column names and JSON output format for `GET /api/v1/risks`.

---

### Step 2: Build the Reproducible Synthetic Dataset Generator (Hours 2–5)
**Goal:** Generate realistic, domain-grounded dairy records with embedded, learnable risk patterns.

1. Use a fixed random seed (`SEED = 42`) in `src/data_gen/generate_synthetic_data.py`.
2. Simulate **180 days** of operations (e.g., 6 months) across:
   - **6–8 Collection Centres** (e.g., Nyeri / Kieni East synthetic centres)
   - **10–12 Transport Routes**
   - **150–250 Synthetic Farmers**
   - ~25,000–40,000 delivery rows (or aggregated centre-route-day rows for modelling).
3. Embed realistic, causal **risk mechanisms** (with stochastic noise so the model isn't trivially 100% accurate):
   - **Spoilage driver:** Elevated `cooler_temp_c` (> 6°C), `cooler_downtime_flag == 1`, high `ambient_temp_c`, and long `route_duration_mins` / `delay_mins` increase spoilage probability.
   - **Rejection driver:** Failed `alcohol_test_pass`, abnormal `lactometer_reading`, high `milk_temp_c`, and recurring centre/farmer quality issues increase rejection probability.
   - **Spillage driver:** High `litres_loaded` near vehicle/centre capacity, rough/rainy routes (`rainfall_mm`), and specific high-variance routes increase `litres_loaded - litres_received` (spillage).
4. Inject realistic **data quality edge cases** (e.g., 1–2% missing temps, occasional whitespace/case inconsistencies) into a separate `sample_messy_upload.csv` to test the validation pipeline, while keeping the main dataset clean and well-structured.
5. Tag every record with `is_synthetic = True` and `data_source = "synthetic_demo_data"`.

---

### Step 3: Build Data Validation & Preprocessing Pipeline (Hours 5–8)
**Goal:** Clean, validate, and standardise incoming CSVs reliably.

1. **Schema Validation (`src/pipeline/schemas.py`):**
   - Use **Pydantic** to validate required columns, data types, date formats, and physical bounds (e.g., `litres_collected >= 0`, `milk_temp_c` between `0` and `45`).
   - Return a structured validation report for the UI: `records_received`, `records_accepted`, `records_rejected`, `date_range`, and `validation_issues` (row + reason).
2. **Cleaning & Standardisation (`src/pipeline/preprocess.py`):**
   - Standardise IDs (`strip().upper()`), parse timestamps to ISO-8601, enforce numeric units.
   - Compute derived quantity variance safely: `transit_variance_litres = litres_loaded - litres_received`.
   - Impute non-critical missing sensor values (e.g., median `ambient_temp_c` by date) while flagging missingness indicators.

---

### Step 4: Feature Engineering & Target Definition (Hours 8–11)
**Goal:** Aggregate to the primary decision unit (**Route-Day** and **Centre-Day**) with zero data leakage.

1. **Analysis Unit:** Primary = **Centre-Day** and **Route-Day** (matching the Risk Watchlist in Section 6 & 9).
2. **Prediction Targets:**
   - `target_any_loss` (binary): Whether the route/centre experiences a high loss event (> threshold % or > X litres) on day $t$.
   - Sub-targets (multi-output or separate binary classifiers): `target_rejection`, `target_spoilage`, `target_spillage`.
3. **Strictly Pre-Prediction Features (computed using data up to day $t-1$, or pre-delivery operational state):**
   - Rolling 7-day and 14-day loss rate, rejection rate, spoilage rate, and spillage variance (`shift(1)` to prevent leakage!).
   - Rolling 7-day average `delay_mins` and `route_duration_mins`.
   - Rolling 7-day `cooler_downtime_count` and mean `cooler_temp_c`.
   - Volume trend: 7-day rolling volume vs. 30-day average (detects sudden surges).
   - Contextual features: `day_of_week`, `session`, `ambient_temp_c`, `rainfall_mm`.

---

### Step 5: Baseline Model + XGBoost Training & Evaluation (Hours 11–15)
**Goal:** Train, evaluate, and persist a working ML pipeline.

1. **Temporal Split:**
   - Train: Days 1–120
   - Validation: Days 121–150
   - Held-out Test: Days 151–180
2. **Baseline Model:**
   - Simple heuristic (rolling 14-day loss rate) + Logistic Regression.
3. **XGBoost Classifier (`xgboost.XGBClassifier`):**
   - Handle class imbalance with `scale_pos_weight`.
   - Tune key hyperparameters conservatively (`max_depth=4`, `learning_rate=0.05`, `n_estimators=200`, `subsample=0.8`, `colsample_bytree=0.8`) to avoid overfitting.
   - Evaluate on the held-out test set using **ROC-AUC**, **PR-AUC**, **F1-score**, and **Precision@Top-K** (how accurately the top-ranked watchlist items catch real losses).
4. **Risk Score & Band Mapping:**
   - Convert predicted probability $p \in [0, 1]$ into a `risk_score` (`0–100`).
   - Map to `risk_level`: `Low` (`< 35`), `Medium` (`35–69`), `High` (`>= 70`).
5. **Save Artifacts:** Save trained XGBoost model (`artifacts/xgb_risk_model.json`), feature list, and evaluation metrics (`artifacts/metrics.json`) with `model_version` and `trained_at`.

---

### Step 6: Explainability (SHAP), Anomaly Detection & Recommendations (Hours 15–18)
**Goal:** Turn raw risk scores into human-readable decisions.

1. **SHAP Explainability (`src/models/explain.py`):**
   - Use `shap.TreeExplainer(model)` to get per-row feature contributions.
   - Extract the top 3 positive risk drivers and translate feature names into plain English (e.g., `rolling_7d_cooler_downtime` → *"Repeated cooler downtime over the last 7 days"*).
2. **Anomaly Detection (`src/models/anomaly.py`):**
   - Run `IsolationForest` (or rolling Z-score > 2.5) on `transit_variance_litres`, `rejection_rate`, and `litres_collected` to flag sudden operational anomalies.
3. **Recommendation Engine (`src/models/recommend.py`):**
   - Map top SHAP drivers to practical operational actions (e.g., cooler downtime → *"Inspect cooling unit and verify backup power before next collection"*; route delay → *"Review dispatch schedule and route sequence"*).
4. **Inference Interface (`src/service/inference.py`):**
   - Expose a clean Python function `score_dataframe(df) -> list[dict]` that Franklin's FastAPI backend can call directly after CSV ingestion.

---

## 4. Immediate Next Step

Start with **Step 1 & Step 2**:
1. Confirm the exact CSV column names and JSON risk payload with **Franklin**.
2. Create `requirements.txt`, `docs/data_dictionary.md`, and `src/data_gen/generate_synthetic_data.py` so we have a real, reproducible synthetic CSV ready for the whole team today.
