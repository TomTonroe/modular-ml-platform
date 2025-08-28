"""
Model Inference panel - run predictions on trained models.

Main panel orchestration and registration.
"""

from __future__ import annotations
import streamlit as st
import requests
from .. import register_panel
# All UI components now use Streamlit built-ins directly
from .model_selection import render_model_selection
from .feature_input import render_feature_input
from .prediction import render_prediction_section

try:
    from core.config.settings import get_settings
    API_URL = get_settings().api_url
except ImportError:
    API_URL = "http://localhost:8000"  # Fallback


def _check_api_status() -> bool:
    """Check if the API is available and display status."""
    try:
        health_response = requests.get(f"{API_URL}/health", timeout=5)
        if health_response.status_code == 200:
            st.success("**API Status**: Prediction API is running and ready")
            return True
        else:
            st.warning(f"**API Warning**: API responded with status {health_response.status_code}")
            return False
    except Exception:
        st.error("**API Offline**: Prediction API is not running. Start it with: `make api`")
        st.markdown("---")
        st.info("You can still explore the interface, but predictions won't work without the API.")
        return False


@register_panel("Model Inference")
def panel_model_inference() -> None:
    """Interactive model inference panel."""
    
    st.title("Model Inference")
    st.markdown("Run predictions on trained models • *Interactive model testing and validation*")
    
    # Check API availability
    api_available = _check_api_status()
    
    # Model selection section
    selected_model, model_metadata = render_model_selection()
    
    if selected_model is None:
        return  # No models available
    
    st.markdown("---")
    
    # CSV upload section
    input_data = render_feature_input(selected_model)
    
    st.markdown("---")
    
    # Prediction section
    render_prediction_section(selected_model, input_data, api_available)
    
    # Help section
    with st.expander("How to Use Model Inference"):
        st.markdown("""
        **Steps:**
        1. **Select Model**: Choose from MLflow registry
        2. **Upload CSV**: Upload a CSV file with the required feature columns
        3. **Run Prediction**: Click "Predict" to get results for the first row
        4. **View Results**: See prediction value and model details
        
        **Tips:**
        - CSV should contain all required columns (shown above the upload)
        - Predictions are automatically logged to the database
        - Use "Quick Test" to verify API connectivity
        - Check Database Analytics to see prediction history
        """)