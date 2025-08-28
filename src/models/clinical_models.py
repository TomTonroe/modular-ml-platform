"""Clinical prediction models for SPARCS dataset.

Clinical decision support tasks:
- Emergency Department utilization prediction
- Severity of illness classification
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .training_utils import (
    train_test_split_data,
    train_hist_classifier,
    calculate_classification_metrics,
    save_model_artifacts,
)
from features.sparcs_features import build_admission_feature_subset, build_ed_utilization_features


def train_severity(df: pd.DataFrame, artifacts_root: Path) -> Path:
    """APR Severity of Illness classification using Random Forest."""
    severity_col = "APR Severity of Illness Code"
    if severity_col not in df.columns:
        raise ValueError(f"{severity_col} column missing.")

    # Use admission-time features (no cost/discharge info)
    features = build_admission_feature_subset(df)
    y = df[severity_col].astype(str)

    # Train/test split
    X_train, X_val, y_train, y_val = train_test_split_data(features, y, stratify=True)

    # Train Random Forest
    clf = RandomForestClassifier(n_estimators=140, max_depth=14, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_val)

    # Calculate metrics
    metrics = calculate_classification_metrics(y_val, pred)
    metrics.update(
        {
            "task": "clinical_severity",
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "feature_count": features.shape[1],
            "model_type": "random_forest",
        }
    )

    # Simple metadata
    metadata = {
        "feature_columns": list(features.columns),
        "model_type": "random_forest_classifier",
        "target_column": severity_col,
    }

    return save_model_artifacts(clf, metrics, metadata, artifacts_root / "clinical_severity")


def train_ed_utilization_clean(df: pd.DataFrame, artifacts_root: Path) -> Path:
    """ED utilization prediction using HistGradientBoosting."""
    target_col = "Emergency Department Indicator"
    if target_col not in df.columns:
        raise ValueError(f"'{target_col}' column required for ED utilization prediction.")

    # Filter to clean binary classes (Y/N only)
    ed_clean = df[df[target_col].isin(["Y", "N"])].copy()

    if len(ed_clean) == 0:
        raise ValueError("No clean ED utilization data found (Y/N values only).")

    print(f"ED utilization: {len(ed_clean):,} clean records (Y/N only)")

    # Build features for ED prediction
    features, meta = build_ed_utilization_features(ed_clean)
    y = ed_clean[target_col]

    # Train/test split
    X_train, X_val, y_train, y_val = train_test_split_data(features, y, stratify=True)

    # Train model
    model = train_hist_classifier(X_train, y_train)
    pred = model.predict(X_val)

    # Calculate metrics
    metrics = calculate_classification_metrics(y_val, pred)
    metrics.update(
        {
            "task": "ed_visit",
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "feature_count": features.shape[1],
            "model_type": "hist_gradient_boosting_classifier",
            "clean_mode": True,
            "classes_included": ["Y", "N"],
            "n_total_records": int(len(df)),
            "n_clean_records": int(len(ed_clean)),
        }
    )

    # Metadata
    metadata = {
        **meta,
        "model_type": "hist_gradient_boosting_classifier",
        "target_column": target_col,
        "feature_columns": list(features.columns),
        "clean_mode": True,
    }

    return save_model_artifacts(model, metrics, metadata, artifacts_root / "ed_visit")
