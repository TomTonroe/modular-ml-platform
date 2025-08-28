from __future__ import annotations
import mlflow
import mlflow.sklearn
from typing import List, Dict, Any
from core.config.settings import get_settings


def list_available_models() -> List[Dict[str, Any]]:
    """
    List all available models in MLflow registry with their stages.

    Returns:
        List of dictionaries containing model information
    """
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    client = mlflow.tracking.MlflowClient()
    models = client.search_registered_models()

    if not models:
        return []

    model_info = []
    for model in models:
        versions = client.search_model_versions(f"name='{model.name}'")
        # Get the latest version for each stage
        latest_versions = {}
        for version in versions:
            stage = version.current_stage or "None"
            if stage not in latest_versions or version.version > latest_versions[stage].version:
                latest_versions[stage] = version

        for version in latest_versions.values():
            model_info.append(
                {
                    "name": model.name,
                    "version": version.version,
                    "stage": version.current_stage or "None",
                    "status": version.status,
                }
            )

    return model_info


def load_model(model_name: str, stage: str = "Production"):
    """
    Load model for API predictions from MLflow model registry.

    Args:
        model_name: Specific model to load (e.g., 'project_task_predictor')
        stage: MLflow model stage ('Production', 'Staging', 'Archived', 'None')

    Returns:
        Loaded model ready for predictions

    Raises:
        ValueError: If no suitable model is found in MLflow registry
    """
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    client = mlflow.tracking.MlflowClient()

    # Load specific model by name
    try:
        # Check if model exists
        try:
            client.get_registered_model(model_name)
        except mlflow.exceptions.RestException:
            # Model doesn't exist, list available models
            available_models = list_available_models()
            if available_models:
                model_names = list(set(model["name"] for model in available_models))
                raise ValueError(
                    f"Model '{model_name}' not found in MLflow registry.\n"
                    f"Available models: {model_names}"
                )
            else:
                raise ValueError(
                    "No models found in MLflow registry. Train and register a model first."
                )

        # Model exists, check if the stage is available
        all_versions = client.search_model_versions(f"name='{model_name}'")
        # Filter to get versions in the specified stage
        stage_versions = [v for v in all_versions if (v.current_stage or "None") == stage]
        # Get the latest version in this stage
        model_versions = (
            [max(stage_versions, key=lambda x: int(x.version))] if stage_versions else []
        )
        if model_versions:
            model_version = model_versions[0]
            model_uri = f"models:/{model_name}/{model_version.version}"
            print(f"Loading model: {model_name} v{model_version.version} ({stage})")

            model = mlflow.sklearn.load_model(model_uri)
            metadata = {
                "name": model_name,
                "version": model_version.version,
                "stage": stage,
                "uri": model_uri,
                "run_id": model_version.run_id,
                "description": model_version.description or "",
            }

            return {"model": model, "metadata": metadata}
        else:
            # Model exists but stage doesn't, show available stages
            available_stages = list(set((v.current_stage or "None") for v in all_versions))

            if available_stages:
                raise ValueError(
                    f"Model '{model_name}' exists but no version found in '{stage}' stage.\n"
                    f"Available stages for '{model_name}': {available_stages}"
                )
            else:
                raise ValueError(f"Model '{model_name}' exists but has no versions in any stage.")

    except ValueError:
        # Re-raise ValueError with our custom messages
        raise
    except Exception as e:
        raise ValueError(f"Failed to load model '{model_name}': {e}")


def get_model_feature_schema(model_name: str, stage: str = "Production") -> List[str]:
    """Extract feature names from MLflow model metadata."""
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    client = mlflow.tracking.MlflowClient()

    # Get model version
    all_versions = client.search_model_versions(f"name='{model_name}'")
    stage_versions = [v for v in all_versions if (v.current_stage or "None") == stage]

    if not stage_versions:
        return []

    model_version = max(stage_versions, key=lambda x: int(x.version))

    # Get feature names from model signature
    model_uri = f"models:/{model_name}/{model_version.version}"
    model_details = mlflow.models.get_model_info(model_uri)

    if model_details.signature and model_details.signature.inputs:
        return [
            input_spec.name
            for input_spec in model_details.signature.inputs.inputs
            if hasattr(input_spec, "name") and input_spec.name
        ]

    # Get feature names from run tags
    if model_version.run_id:
        run = client.get_run(model_version.run_id)
        tags = run.data.tags or {}

        for tag_key in ["feature_names", "feature_columns"]:
            if tag_key in tags:
                return [name.strip() for name in tags[tag_key].split(",")]

    return []


def get_model_metrics_from_mlflow(model_name: str, stage: str = "Production") -> Dict[str, Any]:
    """Extract model metrics from MLflow run data."""
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    client = mlflow.tracking.MlflowClient()

    # Get model version
    all_versions = client.search_model_versions(f"name='{model_name}'")
    stage_versions = [v for v in all_versions if (v.current_stage or "None") == stage]

    if not stage_versions:
        return {}

    model_version = max(stage_versions, key=lambda x: int(x.version))

    # Get metrics from the training run
    if model_version.run_id:
        run = client.get_run(model_version.run_id)
        metrics = run.data.metrics or {}

        # Return only numeric metrics
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    return {}
