"""Length of Stay category classification for SPARCS dataset.

LOS bucket classification using HistGradientBoosting.
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

from .training_utils import (
    train_test_split_data,
    train_hist_classifier,
    calculate_class_weights,
    calculate_classification_metrics,
    save_model_artifacts,
    remove_leakage_features,
)
from features.sparcs_features import build_base_features

LOS_BUCKETS = {
    "bins": [-1, 2, 5, 9, 10**6],
    "labels": [0, 1, 2, 3],
    "descriptions": {
        0: "Short (1-2 days)",
        1: "Standard (3-5 days)",
        2: "Extended (6-9 days)",
        3: "Long (10+ days)",
    },
}


def train_los_bucket(df: pd.DataFrame, artifacts_root: Path) -> Path:
    """Length of Stay bucket classification with gradient boosting."""
    if "Length of Stay" not in df.columns and "LOS_bucket" not in df.columns:
        raise ValueError("Length of Stay column required.")

    # Create LOS buckets if not present
    if "LOS_bucket" not in df.columns:
        los = pd.to_numeric(df["Length of Stay"], errors="coerce")
        mask = ~los.isna()
        df = df.loc[mask].copy()
        df["LOS_bucket"] = pd.cut(
            los.loc[mask],
            bins=LOS_BUCKETS["bins"],
            labels=LOS_BUCKETS["labels"],
        )

    # Build features
    features, meta = build_base_features(df)

    # Remove target leakage
    features = remove_leakage_features(features, ["Length of Stay"], meta, "dropped_for_target")

    # Engineer cost-based features (before potential cost feature removal)
    if "Total Costs" in df.columns and "Length of Stay" in df.columns:
        los_num = pd.to_numeric(df["Length of Stay"], errors="coerce").replace(0, np.nan)
        costs = pd.to_numeric(df["Total Costs"], errors="coerce")
        cost_per_day = (costs / los_num).replace([np.inf, -np.inf], np.nan).fillna(0)
        features["cost_per_day"] = cost_per_day
        meta.setdefault("engineered_features", []).append("cost_per_day")

    if "Total Costs" in df.columns and "Total Charges" in df.columns:
        tc = pd.to_numeric(df["Total Costs"], errors="coerce")
        ch = pd.to_numeric(df["Total Charges"], errors="coerce")
        charge_to_cost_ratio = (ch / (tc + 1)).clip(0, 1000)
        features["charge_to_cost_ratio"] = charge_to_cost_ratio
        meta.setdefault("engineered_features", []).append("charge_to_cost_ratio")

    # Target
    y = df["LOS_bucket"].astype(str)

    # Train/test split
    X_train, X_val, y_train, y_val = train_test_split_data(features, y, stratify=True)

    # Calculate class weights for imbalanced data
    class_weights = calculate_class_weights(y_train)
    sample_weights = y_train.map(class_weights).values

    # Train model
    model = train_hist_classifier(X_train, y_train, sample_weights=sample_weights)
    pred = model.predict(X_val)

    # Calculate metrics
    metrics = calculate_classification_metrics(y_val, pred)
    metrics.update(
        {
            "task": "los_category",
            "classes": sorted(y.unique()),
            "class_descriptions": LOS_BUCKETS["descriptions"],
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "feature_count": features.shape[1],
            "model_type": "hist_gradient_boosting_classifier",
            "class_weights": class_weights,
            "class_distribution": y_train.value_counts().to_dict(),
            "engineered_features": meta.get("engineered_features", []),
        }
    )

    # Metadata
    metadata = {
        **meta,
        "model_type": "hist_gradient_boosting_classifier",
        "target_column": "LOS_bucket",
        "feature_columns": list(features.columns),
    }

    return save_model_artifacts(model, metrics, metadata, artifacts_root / "los_category")
