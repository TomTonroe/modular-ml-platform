"""Feature engineering utilities for SPARCS dataset.

Essential feature builders for the 4 core models:
- Base features for LOS classification
- Cost prediction features (admission-time only)
- Clinical features for severity classification
- ED utilization features
"""

from __future__ import annotations
from typing import Dict, Tuple
import pandas as pd
import numpy as np


def _top_or_other(series: pd.Series, top_n: int = 20, min_freq: int = 10) -> pd.Series:
    """Keep top N most frequent values, replace others with 'OTHER'."""
    vc = series.value_counts()
    allowed = set(vc[vc >= min_freq].head(top_n).index.tolist())
    return series.where(series.isin(allowed), other="OTHER")


def build_base_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Build base feature set for SPARCS models."""
    work = df.copy()
    meta: Dict[str, list] = {"engineered_features": []}

    # Age group midpoint (convert age ranges to numeric)
    if "Age Group" in work.columns:

        def _age_mid(v: str) -> float:
            if not isinstance(v, str):
                return np.nan
            v = v.strip()
            if "to" in v:
                parts = v.replace("+", "").split("to")
                try:
                    return (float(parts[0]) + float(parts[1])) / 2.0
                except:
                    return np.nan
            if v.endswith("+"):
                try:
                    return float(v[:-1]) + 5  # rough midpoint
                except:
                    return np.nan
            try:
                return float(v)
            except:
                return np.nan

        work["age_mid"] = work["Age Group"].map(_age_mid)
        meta["engineered_features"].append("age_mid")

    # Cost and LOS derived features
    if "Total Costs" in work.columns:
        costs = pd.to_numeric(work["Total Costs"], errors="coerce")
        safe_costs = costs.clip(lower=0).fillna(0)
        work["log_total_costs"] = np.log1p(safe_costs)
        work["high_cost_flag"] = (costs >= costs.quantile(0.9)).astype(int)
        meta["engineered_features"].extend(["log_total_costs", "high_cost_flag"])

    # Categorical features (simplified set)
    cat_cols = [
        c
        for c in [
            "Gender",
            "Type of Admission",
            "Emergency Department Indicator",
            "APR Medical Surgical Description",
            "Payment Typology 1",
        ]
        if c in work.columns
    ]

    # Clean and limit categorical values
    for col in cat_cols:
        work[col] = work[col].astype(str).fillna("UNKNOWN")
        work[col] = _top_or_other(work[col])

    # One-hot encode categoricals
    feature_frames = []
    if cat_cols:
        oh_data = pd.get_dummies(
            work[cat_cols], prefix=[c.replace(" ", "_") for c in cat_cols], dummy_na=False
        )
        feature_frames.append(oh_data)

    # Numeric features
    numeric_cols = [
        c
        for c in ["APR Severity of Illness Code", "age_mid", "log_total_costs", "high_cost_flag"]
        if c in work.columns
    ]
    if numeric_cols:
        feature_frames.append(work[numeric_cols])

    # Combine all features
    if feature_frames:
        features = pd.concat(feature_frames, axis=1)
    else:
        features = pd.DataFrame(index=work.index)

    meta["feature_columns"] = list(features.columns)
    return features, meta


def build_cost_prediction_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Build admission-time features for cost prediction"""
    features, meta = build_base_features(df)

    # Remove cost targets to prevent leakage
    cost_targets = ["log_total_costs", "high_cost_flag"]
    for col in cost_targets:
        if col in features.columns:
            features = features.drop(columns=[col])
            meta.setdefault("dropped_for_target", []).append(col)

    meta["model_type"] = "cost_prediction"
    meta["deployment_ready"] = True
    return features, meta


def build_admission_feature_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature subset available at admission time (no cost/charge info)."""
    features, _ = build_base_features(df)

    # Remove post-admission features
    exclude_cols = [
        col
        for col in features.columns
        if any(term in col.lower() for term in ["cost", "charge", "total"])
    ]
    keep_cols = [col for col in features.columns if col not in exclude_cols]

    return features[keep_cols]


def build_ed_utilization_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Build features for ED utilization prediction (clean binary Y/N)."""
    features, meta = build_base_features(df)

    # Remove ED indicator columns (our target)
    ed_cols = [col for col in features.columns if col.startswith("Emergency_Department_Indicator")]
    for col in ed_cols:
        if col in features.columns:
            features = features.drop(columns=[col])
            meta.setdefault("dropped_for_target", []).append(col)

    # Add clinical severity indicators
    if "APR Severity of Illness Code" in features.columns:
        severity = features["APR Severity of Illness Code"]
        features["severity_high"] = (severity >= 3).astype(int)
        features["severity_extreme"] = (severity == 4).astype(int)
        meta["engineered_features"].extend(["severity_high", "severity_extreme"])

    meta["model_type"] = "ed_utilization"
    meta["clean_mode"] = True
    return features, meta
