# MilkFlow AI — Synthetic Data & ML Pipeline Foundation

> **Synthetic Data Notice:** All datasets, risk scores, and evaluation metrics in this repository are **synthetic demonstration data** (`is_synthetic = True`, `data_source = "synthetic_demo_data"`). They demonstrate MilkFlow AI's end-to-end intelligence workflow and **must not** be presented as real dairy cooperative performance or real-world clinical/operational validation.

MilkFlow AI turns dairy cooperative collection records into actionable early-warning risk scores, anomaly flags, plain-language SHAP explanations, and supervisor-ready preventive recommendations for **collection routes** and **collection centres**.

---

## 1. Architecture & Pipeline Flow

```text
Raw CSV / Backend DB DataFrames
  │
  ▼  src/pipeline/preprocess.py + schemas.py
Validation, ID Normalisation, Referential & Loss Reconciliation Checks
  │
  ▼  src/pipeline/features.py
Route-Day Aggregation + Strictly Lagged (.shift(1)) 21 Pre-Prediction Features
  │
  ├──▶  src/models/train.py       ──▶ Calibrated XGBoost (Primary + 3 Sub-models)
  ├──▶  src/models/anomaly.py     ──▶ Persisted IsolationForest Anomaly Detector
  ├──▶  src/models/explain.py     ──▶ TreeSHAP Feature Attributions -> Plain English
  └──▶  src/models/recommend.py   ──▶ Rule-Guided Preventive Actions
  │
  ▼  src/service/inference.py
Schema-Validated Watchlist Payload (Routes + Centres) -> FastAPI Backend
```

---

## 2. Quickstart & Reproducibility

### Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run Entire Pipeline (Single Command)
```powershell
.\.venv\Scripts\python.exe run_pipeline.py
```
This runs:
1. `src.data_gen.generate_synthetic_data` → Generates 5 synthetic CSVs in `data/raw/` (`SEED = 42`, 180 days, `38,874` rows, `347,736.1 L` collected, `3.16%` lost).
2. `src.pipeline.preprocess` → Cleans & validates `synthetic_daily_collections.csv` (`38,874` accepted) and verifies `synthetic_sample_messy_upload.csv` (`189` accepted, `11` rejected, `10` cleaned).
3. `src.pipeline.features` → Builds `1,800` route-days (`1,790` model-ready after day-1 shift) in `data/processed/route_day_features.csv`.
4. `src.models.train` → Runs chronological validation grid search, Platt probability calibration, baseline comparisons, and persists `artifacts/`.
5. `src.service.inference` → Scores routes & centres for `2026-11-27` and writes `artifacts/sample_risk_response.json`.

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Expected: **7 passed** (validation rules, zero-leakage guarantees, single-row persisted anomaly detection, centre + route watchlist contract, calibration/metrics sanity, and data dictionary column coverage).

---

## 3. Repository Layout

```text
MilkFlow/
├── run_pipeline.py                # Single-command end-to-end orchestrator
├── requirements.txt               # Pinned Python 3.11 dependencies
├── docs/
│   ├── data_dictionary.md         # Full schema, bounds & synthetic generation rules
│   ├── features_and_targets.md    # 21 pre-prediction features & 4 target definitions
│   └── api_data_contract.md       # Backend/AI JSON contract & sign-off checklist
├── data/
│   ├── raw/                       # Committed synthetic CSVs (labelled synthetic)
│   └── processed/                 # Rebuilt intermediate CSVs (gitignored)
├── src/
│   ├── data_gen/generate_synthetic_data.py
│   ├── pipeline/
│   │   ├── schemas.py             # Pydantic v2 input & output API schemas
│   │   ├── preprocess.py          # Cleaning, deduplication & referential validation
│   │   └── features.py            # Leakage-free Route-Day feature engineering
│   ├── models/
│   │   ├── train.py               # Chronological tuning, Platt calibration & eval
│   │   ├── anomaly.py             # Persisted IsolationForest detector
│   │   ├── explain.py             # TreeSHAP + plain-English driver mapping
│   │   └── recommend.py           # Rule-guided action recommendation engine
│   └── service/inference.py       # Backend Python interface (score_collections_dataframe)
├── artifacts/                     # Trained XGBoost JSON, joblib bundles, metrics & sample JSON
└── tests/test_pipeline.py         # 7 unit & integration tests
```

---

## 4. Model Performance (Chronological Held-Out Test Set)

**Chronological Splits (`1,790` model-ready route-days):**
- **Train:** `2026-06-02` to `2026-09-29` (`1,200` rows, `20.58%` high-loss rate)
- **Validation (Tuning + Platt Calibration + Thresholds):** `2026-09-30` to `2026-10-29` (`300` rows, `19.00%`)
- **Held-Out Test:** `2026-10-30` to `2026-11-27` (`290` rows, `15.86%`)

| Model | ROC-AUC | PR-AUC | F1 | Brier Score (↓ better) | Precision@Top20% |
|---|---:|---:|---:|---:|---:|
| Heuristic (`rolling_14d_loss_rate`) | 0.6421 | 0.2530 | 0.0000 | 0.1293 | 0.2241 |
| Logistic Regression (`balanced`) | **0.7312** | 0.3352 | 0.4286 | 0.1920 | **0.4310** |
| XGBoost (Uncalibrated) | 0.7187 | **0.3395** | 0.1154 | **0.1222** | 0.3276 |
| **XGBoost (`xgb-risk-v1.1.0`, Calibrated)** | 0.7187 | **0.3395** | **0.4348** | 0.1236 | 0.3276 |

### Sub-Target Classifiers (Calibrated XGBoost on Held-Out Test)

| Sub-Target | ROC-AUC | PR-AUC | F1 | Brier Score | Precision@Top20% |
|---|---:|---:|---:|---:|---:|
| `target_rejection` | **0.7765** | 0.3122 | 0.4600 | 0.1087 | 0.3793 |
| `target_spoilage` | 0.7273 | 0.2020 | 0.0000 | 0.0543 | 0.2069 |
| `target_spillage` | 0.6462 | 0.2966 | 0.3107 | 0.1250 | 0.2586 |

---

## 5. Backend Integration Guide (for Franklin)

Both `validate_and_clean_dataframe` and `score_collections_dataframe` accept PostgreSQL query DataFrames directly—no disk CSV dependency is required in production/API handlers:

```python
from src.pipeline.preprocess import validate_and_clean_dataframe
from src.service.inference import score_collections_dataframe

cleaned_df, upload_summary = validate_and_clean_dataframe(
    uploaded_df,
    centres_df=db_centres_df,
    routes_df=db_routes_df,
    farmers_df=db_farmers_df,
)

risk_watchlist = score_collections_dataframe(
    collections_df,
    as_of_date="2026-11-27",
    entity_type="all",  # "route", "centre", or "all"
    centres_df=db_centres_df,
    routes_df=db_routes_df,
    farmers_df=db_farmers_df,
)
```

- Full schema & JSON payload examples: [docs/api_data_contract.md](docs/api_data_contract.md)
- Sample output artifact: [artifacts/sample_risk_response.json](artifacts/sample_risk_response.json)
- Feature & target specifications: [docs/features_and_targets.md](docs/features_and_targets.md)
- Data dictionary: [docs/data_dictionary.md](docs/data_dictionary.md)

---

## 6. Known Limitations & Responsible Use
1. **Linear vs. Tree Ranking:** On this 1,200-row synthetic route-day set, Logistic Regression achieves slightly higher global ROC-AUC (`0.7312` vs. `0.7187`) while Calibrated XGBoost achieves higher PR-AUC (`0.3395`), higher F1 (`0.4348`), far better probability calibration (Brier `0.1236` vs. `0.1920`), and exact per-row TreeSHAP drivers.
2. **Rare-Event Thresholding:** `target_spoilage` has low prevalence (`8.49%` overall, lower in the cool test month), yielding strong ranking (`0.7273` ROC-AUC) but conservative binary F1 (`0.0`) at threshold `0.15`.
3. **Human-in-the-Loop Guardrail:** Risk scores (`Low < 25`, `Medium 25–54`, `High >= 55`) are prioritisation aids for cooperative supervisors. They must never be used to automatically reject milk or penalise farmers.
