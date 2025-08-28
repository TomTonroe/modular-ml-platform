"""Cost prediction models for SPARCS dataset.

Cost predictor using HistGradientBoosting.
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

from .training_utils import (
    train_test_split_data,
    train_hist_regressor,
    calculate_regression_metrics,
    save_model_artifacts,
)
from features.sparcs_features import build_cost_prediction_features

# Constants moved from sparcs_constants.py
DATA_LIMITS = {
    "max_cost": 3_000_000,  # Dollars
    "min_cost": 0,  # Dollars
}

COST_RANGES = {
    "low": {"min": 0, "max": 10000},
    "medium": {"min": 10000, "max": 30000},
    "high": {"min": 30000, "max": 100000},
    "very_high": {"min": 100000, "max": float("inf")},
}


def train_cost_predictor(df: pd.DataFrame, artifacts_root: Path) -> Path:
    """cost predictor using admission-time features only."""
    if "Total Costs" not in df.columns:
        raise ValueError("Total Costs column required for cost prediction.")

    # Clean target data
    costs_raw = pd.to_numeric(df["Total Costs"], errors="coerce")
    valid_mask = (
        costs_raw.notna()
        & (costs_raw > DATA_LIMITS["min_cost"])
        & (costs_raw <= DATA_LIMITS["max_cost"])
    )

    if not valid_mask.any():
        raise ValueError("No valid Total Costs values found.")

    df_clean = df.loc[valid_mask].copy()
    costs_clean = costs_raw.loc[valid_mask]

    print(
        f"Cost predictor: {len(df_clean):,} valid records "
        f"(removed {len(df) - len(df_clean):,} outliers/invalid)"
    )

    # Build features (admission-time only)
    features, meta = build_cost_prediction_features(df_clean)

    # Prepare target (log-transformed for right-skewed distribution)
    y_raw = costs_clean.values
    y_log = np.log1p(y_raw)

    print(f"Target stats - Raw: ${y_raw.mean():,.0f} mean, ${np.median(y_raw):,.0f} median")

    # Train/test split
    X_train, X_val, y_train_log, y_val_log = train_test_split_data(
        features, pd.Series(y_log), stratify=False
    )
    y_val_raw = np.expm1(y_val_log)

    # Train model
    model = train_hist_regressor(X_train, y_train_log)
    pred_log = model.predict(X_val)

    # Convert predictions back to original scale
    pred_raw = np.expm1(pred_log)

    # Calculate comprehensive metrics
    log_metrics = calculate_regression_metrics(y_val_log, pred_log)
    raw_metrics = calculate_regression_metrics(y_val_raw, pred_raw)

    # Cost range performance
    range_metrics = {}
    for range_name, bounds in COST_RANGES.items():
        mask = (y_val_raw >= bounds["min"]) & (y_val_raw < bounds["max"])
        if mask.sum() > 0:
            range_mae = mean_absolute_error(y_val_raw[mask], pred_raw[mask])
            with np.errstate(divide="ignore", invalid="ignore"):
                range_mape = (
                    np.mean(np.abs((y_val_raw[mask] - pred_raw[mask]) / y_val_raw[mask])) * 100
                )
                range_mape = np.nan_to_num(range_mape)
            range_metrics[f"{range_name}_mae"] = float(range_mae)
            range_metrics[f"{range_name}_mape"] = float(range_mape)
            range_metrics[f"{range_name}_count"] = int(mask.sum())

    # Combine all metrics
    metrics = {
        "task": "cost_at_admission",
        "model_type": "regression_hist",
        "target_transform": "log1p",
        "deployment_ready": True,
        # Performance on both scales
        "mae_log_scale": log_metrics["mae"],
        "rmse_log_scale": log_metrics["rmse"],
        "r2_log_scale": log_metrics["r2"],
        "mae_dollars": raw_metrics["mae"],
        "rmse_dollars": raw_metrics["rmse"],
        "r2_dollars": raw_metrics["r2"],
        "mape_percent": raw_metrics["mape_percent"],
        # Range-specific performance
        **range_metrics,
        # Dataset info
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_total_records": int(len(df)),
        "n_valid_records": int(len(df_clean)),
        "feature_count": features.shape[1],
    }

    # Metadata
    metadata = {
        **meta,
        "model_type": "regression_hist",
        "target_transform": "log1p",
        "deployment_ready": True,
        "includes_post_admission_features": False,
        "transform_info": {
            "forward": "np.log1p(cost)",
            "inverse": "np.expm1(prediction)",
        },
        "final_feature_columns": list(features.columns),
    }

    return save_model_artifacts(model, metrics, metadata, artifacts_root / "cost_at_admission")
