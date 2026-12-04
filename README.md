# MilkFlow AI (`milkflow-ai`)

AI-powered dairy-loss early-warning and decision-support platform helping dairy cooperatives identify, predict, and prevent milk rejection, spoilage, and spillage across collection centres and transport routes.

> **Synthetic Data Notice:** All datasets, risk scores, and metrics in this repository are synthetic demonstration data (`is_synthetic = True`, `data_source = "synthetic_demo_data"`).

## Repository Structure & Branch Workflow

- `main`: Clean repository baseline.
- `feature/ml-model`: Standalone **AI / Data Engineering** module under [`ml/`](ml/README.md) (synthetic dataset generator, Pydantic validation & preprocessing, 21 leakage-free features, calibrated XGBoost models, persisted Isolation Forest anomaly detector, TreeSHAP explanations, and recommendation engine).

See [ml/README.md](ml/README.md) for setup, reproduction (`python run_pipeline.py`), model evaluation metrics, and backend integration contracts.
