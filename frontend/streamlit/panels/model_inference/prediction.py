"""
Prediction execution component for model inference panel.

Handles API calls, prediction execution, and results display.
"""

from __future__ import annotations
import streamlit as st
import requests
from typing import Dict, Any, Optional
# All UI components now use Streamlit built-ins directly
from ..shared import display_prediction_results

try:
    from core.config.settings import get_settings
    API_URL = get_settings().api_url
except ImportError:
    API_URL = "http://localhost:8000"  # Fallback


def _make_prediction(df: pd.DataFrame, model_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Make batch prediction using the API."""
    try:
        # For now, predict on first row (can extend to batch later)
        first_row_features = df.iloc[0].to_dict()
        
        # Prepare request payload with model selection
        payload = {
            "features": first_row_features,
            "model_name": model_info["name"],
            "model_stage": model_info["stage"]
        }
        
        # Call prediction API
        response = requests.post(
            f"{API_URL}/api/v1/predict",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            return {
                "success": True,
                "prediction": result["prediction"],
                "model_name": result["model_name"],
                "model_version": result["model_version"],
                "model_stage": result["model_stage"],
                "prediction_time_ms": result["prediction_time_ms"],
                "features_used": result["features_used"]
            }
        else:
            return {
                "success": False,
                "error": f"API Error: {response.status_code} - {response.text}"
            }
            
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": "Cannot connect to API server. Make sure it's running with `make api`"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Prediction failed: {str(e)}"
        }


def _run_quick_test(df: pd.DataFrame, model_info: Dict[str, Any]) -> None:
    """Run a quick prediction test with current features."""
    try:
        result = _make_prediction(df, model_info)
        if result and result["success"]:
            st.success("✅ Quick test successful!")
            st.metric("Test Prediction", f"{result['prediction']:.2f}" if isinstance(result['prediction'], (int, float)) else str(result['prediction']))
            st.caption(f"Model: {result['model_name']} v{result['model_version']} ({result['prediction_time_ms']:.1f}ms)")
        else:
            st.error("❌ Quick test failed")
            if result:
                st.error(result['error'])
    except Exception as e:
        st.error(f"Test Error: {str(e)}")


def render_prediction_section(model_info: Dict[str, Any], input_data: pd.DataFrame, 
                            api_available: bool) -> None:
    """Render the prediction execution section."""
    
    st.markdown("### Run Prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("Predict", type="primary", use_container_width=True):
            if input_data is None or input_data.empty:
                st.warning("**No Data**: Please upload a CSV file with prediction data")
            elif not api_available:
                st.error("**API Unavailable**: Cannot make prediction: API is not running")
            else:
                with st.spinner("Running prediction..."):
                    result = _make_prediction(input_data, model_info)
                    
                    if result and result["success"]:
                        st.balloons()
                        st.success("**Prediction Complete**: Prediction completed successfully!")
                        
                        # Display results
                        st.markdown("### Prediction Results")
                        display_prediction_results(result, model_info)
                        
                        st.info("**Database Logged**: This prediction has been automatically logged to the database. View it in the Database Analytics panel.")
                        
                    else:
                        st.error(f"**Prediction Failed**: {result['error'] if result else 'Unknown error occurred'}")
    
    with col2:
        # Quick test button
        if st.button("Quick Test", help="Run prediction with current features"):
            if not api_available:
                st.error("API Unavailable")
            elif input_data is not None and not input_data.empty:
                with st.spinner("Testing..."):
                    _run_quick_test(input_data, model_info)
            else:
                st.warning("Upload CSV first")