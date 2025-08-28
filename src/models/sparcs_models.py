"""SPARCS models interface

Provides a unified interface for all SPARCS prediction tasks by delegating
to specialized model modules.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
import pandas as pd

# Import specialized model training functions
from .cost_models import (
    train_cost_predictor,
)
from .los_models import (
    train_los_bucket,
)
from .clinical_models import (
    train_severity,
    train_ed_utilization_clean,
)

# Task descriptions for the 4 core SPARCS models
TASK_DESCRIPTIONS = {
    "cost_at_admission": "Admission-time cost prediction (deployment ready)",
    "los_category": "Length of stay category classification",
    "ed_visit": "Emergency department visit likelihood (clean features)",
    "clinical_severity": "APR clinical severity classification",
}


# Available training tasks with descriptions
AVAILABLE_TASKS = TASK_DESCRIPTIONS


# Task mapping to training functions (trimmed to core set with clearer names)
TASK_MAP = {
    # Regression: cost at admission (deployment-ready)
    "cost_at_admission": train_cost_predictor,
    # Classification: length of stay categories
    "los_category": train_los_bucket,
    # Classification: will the visit use the ED (clean feature set)
    "ed_visit": train_ed_utilization_clean,
    # Classification: clinical severity (APR)
    "clinical_severity": train_severity,
}


def train_task(task: str, df: pd.DataFrame, artifacts_root: Path, **kwargs) -> Path:
    """Unified interface for all SPARCS training tasks.

    Args:
        task: Task name (must be in AVAILABLE_TASKS)
        df: Input dataframe
        artifacts_root: Directory to save model artifacts
        **kwargs: Task-specific parameters

    Returns:
        Path to saved model artifacts

    Raises:
        ValueError: If task is not recognized
    """
    if task not in TASK_MAP:
        raise ValueError(f"Unknown task '{task}'. Available tasks: {list(TASK_MAP.keys())}")

    # Get the appropriate training function
    train_func = TASK_MAP[task]

    # Call with all provided parameters
    return train_func(df, artifacts_root, **kwargs)


def list_available_tasks() -> Dict[str, str]:
    """List all available training tasks with descriptions."""
    return AVAILABLE_TASKS.copy()


def get_task_info(task: str) -> Dict[str, Any]:
    """Get detailed information about a specific task."""
    if task not in TASK_MAP:
        raise ValueError(f"Unknown task '{task}'. Available: {list(TASK_MAP.keys())}")

    train_func = TASK_MAP[task]

    return {
        "name": task,
        "description": AVAILABLE_TASKS[task],
        "function": train_func.__name__,
        "module": train_func.__module__,
        "docstring": train_func.__doc__,
    }


# import the most commonly used training functions
__all__ = [
    "train_task",
    "AVAILABLE_TASKS",
    "TASK_MAP",
    "list_available_tasks",
    "get_task_info",
    # Individual training functions for direct use (core set)
    "train_cost_predictor",
    "train_los_bucket",
    "train_ed_utilization_clean",
    "train_severity",
]
