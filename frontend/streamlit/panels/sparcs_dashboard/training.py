"""
Model training functionality for SPARCS healthcare models.

Handles training controls, execution, and results display.
"""

from __future__ import annotations
import streamlit as st
import pandas as pd
from pathlib import Path
from ..shared import create_training_controls, display_model_results

try:
    from data.sparcs_loader import load_sparcs_csv
    from models.sparcs_models import train_task
except Exception:
    load_sparcs_csv = None
    train_task = None


@st.cache_data(show_spinner=False)
def _cached_sparcs_load(path: str, rows: int | None, use_cache: bool, force: bool):
    """Cached SPARCS data loading with error handling."""
    if load_sparcs_csv is None:
        return None
    try:
        # Suppress pandas warnings in the Streamlit interface
        import warnings

        warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)

        df = load_sparcs_csv(
            nrows=rows,
            use_parquet_cache=use_cache,
            force_recache=force,
            low_memory=False,  # Prevent mixed type warnings
        )
        return df
    except FileNotFoundError:
        st.error("SPARCS data file not found. Please check your PROJECT_DATA_PATH setting.")
        return None
    except Exception as e:
        st.error(f"Error loading SPARCS data: {str(e)}")
        return None


def render_training_tab() -> None:
    """Render the model training tab."""
    st.header("Model Training")

    if train_task is None:
        st.error("Training module not available. Check that models module is accessible.")
        return

    # Training controls using shared utility
    st.subheader("Train New Model")

    tasks = ["cost_at_admission", "los_category", "ed_visit", "clinical_severity"]
    descriptions = {
        "cost_at_admission": "Admission-time cost prediction (deployment ready)",
        "los_category": "Length of stay category classification",
        "ed_visit": "Emergency department visit likelihood (clean features)",
        "clinical_severity": "APR clinical severity classification",
    }

    task, sample_rows = create_training_controls(tasks, descriptions)

    if st.button("Train Model", type="primary"):
        try:
            with st.spinner(f"Training {task} model..."):
                # Load data for training
                df = _cached_sparcs_load("", sample_rows, True, False)

                if df is not None:
                    artifacts_path = train_task(task, df, Path("artifacts"))
                    st.success("Model trained successfully!")
                    st.success(f"Artifacts saved to: {artifacts_path}")
                else:
                    st.error("No data available for training")
        except Exception as e:
            st.error(f"Training failed: {str(e)}")

    # Model results using shared utility
    st.subheader("Trained Models")
    display_model_results("default")
