"""
Single-command orchestrator for the MilkFlow AI synthetic data & ML pipeline.

Runs end-to-end:
  1. Generate synthetic dairy CSV datasets (data/raw/)
  2. Validate, clean & preprocess records (data/processed/cleaned_daily_collections.csv)
  3. Engineer leakage-free route-day features & targets (data/processed/route_day_features.csv)
  4. Tune, calibrate & evaluate Baseline + XGBoost + Anomaly models (artifacts/)
  5. Generate sample watchlist risk response JSON (artifacts/sample_risk_response.json)
"""

from __future__ import annotations

from src.data_gen.generate_synthetic_data import main as generate_data
from src.models.train import main as train_models
from src.pipeline.features import main as build_features
from src.pipeline.preprocess import main as preprocess_data
from src.service.inference import main as run_inference


def main() -> None:
    print("=== [1/5] Generating synthetic dairy datasets ===")
    generate_data()

    print("\n=== [2/5] Validating and cleaning daily collections ===")
    preprocess_data()

    print("\n=== [3/5] Engineering leakage-free route-day features ===")
    build_features()

    print("\n=== [4/5] Tuning, calibrating, and evaluating ML models ===")
    train_models()

    print("\n=== [5/5] Generating sample route & centre risk watchlist ===")
    run_inference()

    print("\nPipeline finished cleanly.")


if __name__ == "__main__":
    main()
