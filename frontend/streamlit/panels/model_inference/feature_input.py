from __future__ import annotations
import streamlit as st
import pandas as pd
import requests
from typing import Dict, Any, Optional

try:
    from core.config.settings import get_settings
    API_URL = get_settings().api_url
except ImportError:
    API_URL = "http://localhost:8000"


def get_model_feature_names(model_info: Dict[str, Any]) -> list[str]:
    """Get required feature names for the selected model from API."""
    try:
        response = requests.get(
            f"{API_URL}/api/v1/models/{model_info['name']}/features",
            params={"stage": model_info["stage"]},
            timeout=5
        )
        if response.status_code == 200:
            data = response.json()
            return data.get("feature_names", [])
    except Exception:
        pass
    
    return []


def render_feature_input(model_info: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """Render simplified CSV upload interface and return the data."""
    st.markdown("### Upload Data for Prediction")
    
    # Create unique key based on model info to ensure updates when model changes
    model_key = f"{model_info.get('name', 'unknown')}_{model_info.get('stage', 'unknown')}"
    
    # Get required feature names (this will be called each time model changes)
    required_features = get_model_feature_names(model_info)
    
    # Reset file uploader when model changes
    if st.session_state.get("current_model_key") != model_key:
        st.session_state.current_model_key = model_key
        st.rerun()
    
    # Display required features
    if required_features:
        st.markdown("**Required CSV Columns:**")
        feature_cols = st.columns(min(3, len(required_features)))
        for i, feature in enumerate(required_features):
            with feature_cols[i % 3]:
                st.code(feature)
    
    # CSV upload with key based on model to reset when model changes
    uploaded_file = st.file_uploader(
        "Upload CSV file with prediction data",
        type="csv",
        help="CSV should contain the required columns for this model",
        key=f"csv_uploader_{model_key}"
    )
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        
        if df.empty:
            st.error("CSV file is empty")
            return None
        
        # Check for required columns
        if required_features:
            missing_cols = [col for col in required_features if col not in df.columns]
            if missing_cols:
                st.error(f"Missing columns: {', '.join(missing_cols)}")
                return None
        
        # Show preview and return data
        st.dataframe(df.head(10), use_container_width=True)
        st.success(f"Loaded {len(df)} rows")
        return df
    
    return None