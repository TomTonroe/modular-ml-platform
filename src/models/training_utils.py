"""Training utilities for SPARCS models.

This example focuses on HistGradientBoosting models only:
- Model training setup and configuration
- Metrics calculation and saving
- Artifact management
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Tuple
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    r2_score,
)
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


# Default model parameters
HIST_CLASSIFICATION_PARAMS = {
    "learning_rate": 0.08,
    "max_depth": 6,
    "max_iter": 350,
    "min_samples_leaf": 40,
    "l2_regularization": 0.0,
    "random_state": 42,
}

HIST_REGRESSION_PARAMS = {
    "learning_rate": 0.08,
    "max_depth": 6,
    "max_iter": 350,
    "min_samples_leaf": 40,
    "l2_regularization": 0.0,
    "random_state": 42,
}


def train_test_split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    stratify: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Standard train/test split with consistent parameters."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if stratify else None
    )


def calculate_class_weights(y_train: pd.Series) -> dict[str, float]:
    """Calculate balanced class weights."""
    counts = y_train.value_counts()
    return {c: len(y_train) / (len(counts) * v) for c, v in counts.items()}


def train_hist_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weights: np.ndarray = None,
) -> Any:
    """Train HistGradientBoosting classifier."""
    model = HistGradientBoostingClassifier(**HIST_CLASSIFICATION_PARAMS)
    model.fit(X_train, y_train, sample_weight=sample_weights)
    return model


def train_hist_regressor(X_train: pd.DataFrame, y_train: pd.Series) -> Any:
    """Train HistGradientBoosting regressor."""
    model = HistGradientBoostingRegressor(**HIST_REGRESSION_PARAMS)
    model.fit(X_train, y_train)
    return model


def calculate_classification_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
    """Calculate standard classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def calculate_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    """Calculate standard regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # Calculate MAPE (Mean Absolute Percentage Error)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        mape = np.nan_to_num(mape)  # Handle division by zero

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape_percent": float(mape),
    }


def save_model_artifacts(
    model: Any, metrics: dict[str, Any], metadata: dict[str, Any], output_dir: Path
) -> Path:
    """Save model, metrics, and metadata consistently."""
    from joblib import dump

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    dump(model, output_dir / "model.joblib")

    # Save metrics
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Save metadata
    (output_dir / "meta.json").write_text(json.dumps(metadata, indent=2))

    return output_dir


def remove_leakage_features(
    features: pd.DataFrame,
    leakage_cols: list[str],
    meta: dict[str, Any],
    leakage_type: str = "dropped_for_leakage",
) -> pd.DataFrame:
    """Remove leakage features and track in metadata."""
    removed_cols = []
    for col in leakage_cols:
        if col in features.columns:
            features = features.drop(columns=[col])
            removed_cols.append(col)

    if removed_cols:
        meta.setdefault(leakage_type, []).extend(removed_cols)

    return features
