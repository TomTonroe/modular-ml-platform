"""
Shared model utilities for Streamlit panels.

Functions for model discovery, loading, and metadata handling via API.
"""

from __future__ import annotations
import requests
from typing import Dict, Any, Optional

try:
    from core.config.settings import get_settings

    API_URL = get_settings().api_url
except ImportError:
    API_URL = "http://localhost:8000"  # Fallback


def get_available_models() -> Dict[str, Dict[str, Any]]:
    """Get available models from API /api/v1/models endpoint."""
    try:
        response = requests.get(f"{API_URL}/api/v1/models", timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = {}

            for model in data.get("models", []):
                model_key = f"api_{model['name']}_{model['version']}_{model['stage']}"
                models[model_key] = {
                    "type": "api",
                    "name": model["name"],
                    "version": model["version"],
                    "stage": model["stage"],
                    "status": model.get("status", "READY"),
                    "display_name": f"{model['name']} v{model['version']} ({model['stage']})",
                }
            return models
        else:
            print(f"API error getting models: {response.status_code}")
            return {}
    except Exception as e:
        print(f"Error loading models from API: {e}")
        return {}


def load_model_metadata(model_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Load model metadata including metrics from MLflow."""
    if model_info["type"] == "api":
        # Fetch metrics from MLflow via API
        try:
            metrics_response = requests.get(
                f"{API_URL}/api/v1/models/{model_info['name']}/metrics",
                params={"stage": model_info["stage"]},
                timeout=5
            )
            
            mlflow_metrics = {}
            if metrics_response.status_code == 200:
                metrics_data = metrics_response.json()
                mlflow_metrics = metrics_data.get("metrics", {})
        except Exception:
            mlflow_metrics = {}
        
        return {
            "name": model_info["name"],
            "version": model_info["version"],
            "stage": model_info["stage"],
            "status": model_info.get("status", "READY"),
            "source": "MLflow Registry (via API)",
            "mlflow_metrics": mlflow_metrics,
        }
    return None


