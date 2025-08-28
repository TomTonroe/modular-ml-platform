"""
Generic CSV loader with performance optimizations.

This is a simple example of how to load CSV data with basic optimizations.
Copy and modify this for your project-specific needs.
"""

from pathlib import Path
import pandas as pd
from typing import Optional


def load_csv(
    csv_path: str | Path, nrows: Optional[int] = None, use_parquet_cache: bool = True
) -> pd.DataFrame:
    """
    Load CSV with automatic Parquet caching for performance.

    Args:
        csv_path: Path to CSV file
        nrows: Limit rows for sampling/testing (None = load all)
        use_parquet_cache: Cache as Parquet for faster subsequent loads

    Returns:
        DataFrame with basic memory optimizations applied

    Example:
        # Load full dataset (cached as Parquet)
        df = load_csv("data/my_dataset.csv")

        # Load sample for exploration
        df = load_csv("data/my_dataset.csv", nrows=1000)
    """
    csv_path = Path(csv_path)
    parquet_path = csv_path.with_suffix(".parquet")

    # Use Parquet cache if available (much faster than CSV)
    if use_parquet_cache and parquet_path.exists() and nrows is None:
        print(f"Loading cached data from {parquet_path.name}")
        return pd.read_parquet(parquet_path)

    # Load CSV
    print(f"Loading CSV from {csv_path.name}")
    df = pd.read_csv(csv_path, low_memory=False, nrows=nrows)

    # Basic memory optimization - downcast numeric types
    for col in df.select_dtypes(include=["int", "float"]).columns:
        if pd.api.types.is_integer_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")

    # Cache as Parquet for future loads (only if loading full dataset)
    if use_parquet_cache and nrows is None:
        try:
            df.to_parquet(parquet_path, index=False)
            print(f"Cached data as {parquet_path.name}")
        except ImportError:
            print("Warning: Parquet caching unavailable - install pyarrow or fastparquet")
        except Exception as e:
            print(f"Warning: Could not cache as Parquet: {e}")

    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def get_basic_info(df: pd.DataFrame) -> dict:
    """Get basic information about a dataset."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        "null_counts": df.isnull().sum().to_dict(),
        "numeric_columns": list(df.select_dtypes(include=["number"]).columns),
        "text_columns": list(df.select_dtypes(include=["object"]).columns),
    }
