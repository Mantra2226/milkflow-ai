"""
Operational anomaly detection for MilkFlow AI using a persisted Isolation Forest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ANOMALY_FEATURES: list[str] = [
    "rolling_7d_loss_rate",
    "rolling_7d_avg_delay_mins",
    "rolling_7d_cooler_downtime_rate",
    "rolling_7d_transit_variance_litres",
    "volume_ratio_7d_vs_30d",
]


def fit_anomaly_detector(
    train_features_df: pd.DataFrame,
    contamination: float = 0.08,
    random_state: int = 42,
) -> Pipeline:
    """Fit an imputer + IsolationForest pipeline once on training route-days."""
    X = train_features_df[ANOMALY_FEATURES].copy()
    detector = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("iso", IsolationForest(contamination=contamination, random_state=random_state)),
        ]
    )
    detector.fit(X)
    return detector


def score_route_anomalies(
    features_df: pd.DataFrame,
    detector: Pipeline,
) -> pd.DataFrame:
    """Score route-day rows (even single-day slices) with a persisted detector."""
    if features_df.empty:
        return pd.DataFrame(columns=["is_anomaly", "anomaly_score"])

    X = features_df[ANOMALY_FEATURES].copy()
    preds = detector.predict(X)  # -1 = anomaly, 1 = normal
    scores = detector.decision_function(X)
    return pd.DataFrame(
        {
            "is_anomaly": preds == -1,
            "anomaly_score": np.round(scores, 4),
        },
        index=features_df.index,
    )


def detect_route_anomalies(
    features_df: pd.DataFrame,
    contamination: float = 0.08,
    random_state: int = 42,
) -> pd.DataFrame:
    """Convenience wrapper when no persisted detector is supplied."""
    if features_df.empty:
        return pd.DataFrame(columns=["is_anomaly", "anomaly_score"])
    if len(features_df) < 5:
        return pd.DataFrame(
            {
                "is_anomaly": np.zeros(len(features_df), dtype=bool),
                "anomaly_score": np.zeros(len(features_df), dtype=float),
            },
            index=features_df.index,
        )
    detector = fit_anomaly_detector(
        features_df, contamination=contamination, random_state=random_state
    )
    return score_route_anomalies(features_df, detector)
