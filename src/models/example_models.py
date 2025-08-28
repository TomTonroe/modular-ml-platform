"""Example models module demonstrating the required interface.

This shows the expected structure for project-specific models.
Copy this file as {your_project}_models.py and implement your training tasks.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import json
import joblib


def train_example_classifier(
    df: pd.DataFrame, artifacts_root: Path, **kwargs
) -> Path:
    """Example binary classification task.
    
    Args:
        df: Training dataframe
        artifacts_root: Directory to save model artifacts
        **kwargs: Additional training parameters
        
    Returns:
        Path to saved artifacts directory
    """
    # Create output directory
    out_dir = artifacts_root / "example_classifier"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Simple feature selection (use numeric columns)
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:5]  # First 5 numeric
    if len(numeric_cols) < 2:
        raise ValueError("Need at least 2 numeric columns for example")
    
    X = df[numeric_cols].fillna(0)
    
    # Create synthetic binary target
    y = (X.iloc[:, 0] > X.iloc[:, 0].median()).astype(int)
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Save model
    joblib.dump(model, out_dir / "model.joblib")
    
    # Save metrics
    metrics = {
        "task": "example_classifier",
        "accuracy": float(accuracy),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": list(numeric_cols),
    }
    
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Save metadata
    metadata = {
        "model_type": "random_forest_classifier",
        "feature_columns": list(numeric_cols),
        "target_column": "synthetic_binary_target",
    }
    
    with open(out_dir / "meta.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    return out_dir


def train_example_regressor(
    df: pd.DataFrame, artifacts_root: Path, **kwargs
) -> Path:
    """Example regression task."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    
    # Create output directory
    out_dir = artifacts_root / "example_regressor"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Simple feature selection
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:5]
    if len(numeric_cols) < 2:
        raise ValueError("Need at least 2 numeric columns for example")
    
    X = df[numeric_cols].fillna(0)
    
    # Create synthetic continuous target
    y = X.iloc[:, 0] + 0.1 * X.iloc[:, 1] + np.random.normal(0, 0.1, len(X))
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Save model
    joblib.dump(model, out_dir / "model.joblib")
    
    # Save metrics
    metrics = {
        "task": "example_regressor",
        "mse": float(mse),
        "r2": float(r2),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": list(numeric_cols),
    }
    
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Save metadata
    metadata = {
        "model_type": "random_forest_regressor",
        "feature_columns": list(numeric_cols),
        "target_column": "synthetic_continuous_target",
    }
    
    with open(out_dir / "meta.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    return out_dir


# Required: Map task names to training functions
AVAILABLE_TASKS = {
    "example_classifier": "Example binary classification with synthetic target",
    "example_regressor": "Example regression with synthetic target",
}

# Map task names to functions
TASK_MAP = {
    "example_classifier": train_example_classifier,
    "example_regressor": train_example_regressor,
}


def train_task(task: str, df: pd.DataFrame, artifacts_root: Path, **kwargs) -> Path:
    """Main training dispatch function.
    
    Args:
        task: Task name from AVAILABLE_TASKS
        df: Training dataframe
        artifacts_root: Directory to save artifacts
        **kwargs: Additional training parameters
        
    Returns:
        Path to saved artifacts directory
    """
    if task not in TASK_MAP:
        raise ValueError(f"Unknown task '{task}'. Available: {list(AVAILABLE_TASKS.keys())}")
    
    return TASK_MAP[task](df, artifacts_root, **kwargs)