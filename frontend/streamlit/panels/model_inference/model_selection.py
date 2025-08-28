"""
Model selection component for model inference panel.

Handles model discovery from MLflow registry via API.
"""

from __future__ import annotations
import streamlit as st
from typing import Dict, Any, Optional, Tuple
from ..shared import get_available_models, load_model_metadata, create_model_info_display

# All UI components now use Streamlit built-ins directly


def render_model_selection() -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Render model selection interface and return selected model + metadata."""

    # Get available models
    available_models = get_available_models()

    if not available_models:
        st.warning(
            "**No Models Found**: No trained models found in MLflow registry. Train a model first!"
        )

        with st.expander("How to train models"):
            st.markdown(
                """
            **Train models using:**
            - **Custom Models** panel for project-specific models
            - **MLflow Experiments** panel for experiment tracking
            - Command line: `make train-mlflow ARGS="--task cost_at_admission --register-model"`
            """
            )
        return None, None

    # Model selection UI
    st.markdown("### Select Model")

    model_names = list(available_models.keys())
    model_displays = [available_models[key]["display_name"] for key in model_names]

    selected_idx = st.selectbox(
        "Choose a trained model:",
        range(len(model_displays)),
        format_func=lambda i: model_displays[i],
    )

    selected_model_key = model_names[selected_idx]
    selected_model = available_models[selected_model_key]

    # Load and display model information
    metadata = load_model_metadata(selected_model)
    create_model_info_display(selected_model, metadata)

    return selected_model, metadata
