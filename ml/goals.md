# MilkFlow AI — Project Goals & Definition of a Complete Working Project

> **Role:** AI / Data Engineer  
> **Sprint:** MilkFlow AI — 72-Hour Build Sprint (JKUAT AI Build Hackday)  
> **Primary Ticket:** `#29 Wednesday — Synthetic Dataset and ML Pipeline Foundation`  
> **Core Promise:** *Don't just report how much milk was lost yesterday. Help the cooperative identify where it is at risk of losing milk tomorrow—and what it can do about it.*

---

## 1. What We Are Trying to Achieve

MilkFlow AI is a **dairy-loss early-warning and decision-support intelligence layer** for dairy cooperatives, milk collection centres, and processors. It does **not** replace existing dairy ERPs or payment systems. Instead, it ingests operational records (via CSV/Excel in the MVP) and turns them into:

1. **Visibility:** Clear summaries of milk collected, delivered, rejected, spoiled, and spilled.
2. **Prediction:** Risk scores (`0–100`) and risk bands (`Low`, `Medium`, `High`) for **collection centres** and **transport routes** (with farmer-level signals where supported).
3. **Anomaly Detection:** Early flags for sudden deviations (e.g., abnormal collection-to-delivery variance, spikes in rejection rates, or cooler temperature excursions).
4. **Explainability:** Plain-language, data-backed reasons explaining *why* a route or centre is flagged (powered by SHAP feature attributions).
5. **Actionability:** Practical, rule-guided preventive recommendations for supervisors and managers—never automated penalties or automatic milk rejection.

---

## 2. Specific Objectives for the AI / Data Workstream

### Phase 1: Synthetic Data Foundation (Ticket #29)
- **Realistic, reproducible synthetic dataset** modelled on Kenyan dairy cooperative operations (e.g., Nyeri / Kieni East context: morning/evening collections, collection centres, transport routes, chilling/cooling logs, quality tests, and loss events).
- **Strict synthetic labelling:** Every file, metadata header, and UI/API payload must clearly identify the data as `synthetic_demo_data` so synthetic results are never mistaken for real cooperative performance.
- **No PII:** Use synthetic identifiers (`FRM-0001`, `CTR-01`, `RT-01`) instead of real farmer names or phone numbers.
- **Signal + Noise:** Embed realistic normal operations alongside identifiable failure modes (e.g., cooler downtime → high temperature → spoilage; long route duration + rain → delivery delay → souring/rejection; poor handling/loading → spillage variance) so the ML model learns genuine, explainable patterns.
- **Zero Data Leakage:** Strictly separate outcome labels (`rejected`, `spoiled`, `spilled`, `loss_litres`) from pre-prediction input features.

### Phase 2: Preprocessing, Validation & Contract Alignment
- **Schema & Data Dictionary:** A single source of truth defining every column, data type, unit, allowed range, and nullable rule—agreed upon with **Franklin (Backend)** so CSV uploads map cleanly to PostgreSQL tables and the ML service.
- **Automated Cleaning & Validation Pipeline:** Standardise timestamps, IDs, and units; reject malformed files; flag missing/out-of-range values; and produce an upload validation summary (`records_received`, `records_accepted`, `validation_issues`, `date_range`).

### Phase 3: Feature Engineering & ML Pipeline (XGBoost + Anomaly Detection)
- **Pre-prediction features only:** Rolling historical rejection rates, 7-day/14-day delivery variance, route duration/delay frequency, cooler downtime count, ambient temperature/rain proxies, and volume anomalies.
- **Baseline + XGBoost Model:**
  - Train a simple baseline (e.g., historical rolling loss rate / Logistic Regression) to prove ML adds value.
  - Train **XGBoost** classifier(s) on a **time-based train/test split** (never random split on time-series operational data) to predict loss risk (`rejection`, `spoilage`, `spillage`, and/or combined `high_loss_risk`).
- **Anomaly Detection:** Statistical baseline (z-score / IQR) or Isolation Forest to catch sudden operational spikes.
- **Explainability (SHAP) & Recommendations:** Use `shap.TreeExplainer` on XGBoost to extract the top 3 contributing drivers per risk assessment, then map those drivers to human-readable operational recommendations.

---

## 3. Definition of a Complete Working Project

### A. Definition of Done — Ticket #29 (Wednesday Foundation)
Ticket #29 is **complete** when all of the following are verified and committed:
- [ ] **Synthetic Dataset (CSV):** Reproducible generator script (fixed random seed) + generated CSV(s) covering at least 90–180 days of operations across multiple centres, routes, and farmers, explicitly labelled as synthetic.
- [ ] **Data Dictionary (`docs/data_dictionary.md`):** Documents every entity, field, type, unit, generation logic, and whether it is a feature, identifier, or target.
- [ ] **Preprocessing & Validation Pipeline:** Modular Python code (Pandas + Pydantic) that validates raw CSVs, cleans/standardises records, and outputs model-ready tables without leakage.
- [ ] **Defined Targets & Features:** Clear target definitions for rejection, spoilage, and spillage, plus documented pre-prediction feature engineering logic.
- [ ] **Working Baseline & XGBoost Training Pipeline:** End-to-end runnable script that performs a temporal split, trains a simple baseline and an XGBoost model, logs evaluation metrics (ROC-AUC, PR-AUC, F1, Precision@K), and saves the trained model artifact.
- [ ] **Backend Contract Sync:** Agreed JSON/CSV schema and sample payloads shared with Franklin.

### B. Definition of a Complete End-to-End Hackathon Project (Full MVP)
The overall MilkFlow AI hackathon prototype is **complete** when the 5-minute demo story works reliably end-to-end:
1. **Upload & Validate:** Manager uploads the synthetic CSV via the web UI → backend validates, cleans, stores in PostgreSQL, and returns a clear validation summary.
2. **Overview & Loss Analytics:** Dashboard displays total litres collected, recorded rejected/spoiled/spilled litres, loss rate, estimated KES value at risk, and trends over time.
3. **Risk Watchlist:** Routes and collection centres are ranked as `High`, `Medium`, or `Low` risk using the XGBoost model, clearly badged as `Synthetic demonstration data`.
4. **Risk Detail & Explainability:** Clicking any high-risk route or centre shows its risk score, recent indicators, **top SHAP-driven plain-language explanations**, and **recommended preventive actions**.
5. **Action Logging:** Supervisor records an action taken (owner, status, outcome note) and it persists in the database.
6. **Honest Evaluation & Integrity:** Model metrics vs. baseline are documented, and all outputs clearly state they are synthetic demonstration results—not real cooperative validation.
