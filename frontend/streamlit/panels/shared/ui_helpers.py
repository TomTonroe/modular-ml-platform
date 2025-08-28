"""
Shared UI components and patterns for Streamlit panels.

Common UI elements, forms, and display utilities.
"""

from __future__ import annotations
import pandas as pd
import streamlit as st
from typing import Dict, Any, Optional, List

# All UI components now use Streamlit built-ins directly


def create_model_info_display(
    model_info: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None
) -> None:
    """Create a standardized model information display."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Model Information:**")
        info_data = {
            "Type": model_info["type"].title(),
            "Name": model_info["name"],
        }

        if model_info["type"] in ["mlflow", "api"]:
            info_data["Version"] = model_info["version"]
            info_data["Stage"] = model_info["stage"]
        elif model_info["type"] == "local":
            info_data["Project"] = model_info["project"]

        info_df = pd.DataFrame(list(info_data.items()), columns=["Property", "Value"])
        st.dataframe(info_df, use_container_width=True, height=200)

    with col2:
        st.markdown("**Model Metrics:**")
        if metadata:
            _display_model_metrics(metadata)
        else:
            st.info("No metadata available for this model")


def _display_model_metrics(metadata: Dict[str, Any]) -> None:
    """Display model metrics from metadata."""
    if "mae_dollars" in metadata:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("MAE", f"${metadata['mae_dollars']:,.0f}")
        with col2:
            if "r2_dollars" in metadata:
                st.metric("R² Score", f"{metadata['r2_dollars']:.3f}")
    elif "mlflow_metrics" in metadata:
        ml_metrics = metadata["mlflow_metrics"]
        if ml_metrics:
            metric_items = list(ml_metrics.items())[:4]
            for metric_name, metric_value in metric_items:
                st.metric(metric_name.replace("_", " ").title(), f"{metric_value:.4f}")
    else:
        st.info("No detailed metrics available")


def create_feature_input_form(
    example_features: Dict[str, float], panel_key: str = "default"
) -> Dict[str, float]:
    """Create a dynamic feature input form with multiple input methods."""
    st.markdown("### Input Features")

    # Feature input method
    input_method = st.radio(
        "Input Method:",
        ["Manual Entry", "Upload CSV", "Use Example"],
        horizontal=True,
        key=f"{panel_key}_input_method",
    )

    features = {}

    if input_method == "Manual Entry":
        features = _create_manual_input_form(example_features, panel_key)
    elif input_method == "Upload CSV":
        features = _create_csv_upload_form(panel_key)
    elif input_method == "Use Example":
        features = _create_example_selection_form(panel_key)

    return features


def _create_manual_input_form(
    example_features: Dict[str, float], panel_key: str
) -> Dict[str, float]:
    """Create manual feature input form."""
    st.markdown("**Enter feature values:**")
    cols = st.columns(2)
    features = {}

    for i, (feature_name, default_value) in enumerate(example_features.items()):
        with cols[i % 2]:
            features[feature_name] = st.number_input(
                feature_name.replace("_", " ").title(),
                value=float(default_value),
                key=f"{panel_key}_feature_{feature_name}",
            )

    return features


def _create_csv_upload_form(panel_key: str) -> Dict[str, float]:
    """Create CSV upload form."""
    uploaded_file = st.file_uploader(
        "Upload CSV with features", type="csv", key=f"{panel_key}_csv_upload"
    )
    features = {}

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            if len(df) > 0:
                st.markdown("**CSV Data Preview:**")
                st.dataframe(df.head(), use_container_width=True, height=200)

                # Use first row for prediction
                features = df.iloc[0].to_dict()
                st.success(f"**CSV Loaded**: Using first row with {len(features)} features")
            else:
                st.warning("**Empty CSV**: The uploaded CSV file is empty")
        except Exception as e:
            st.error(f"Error reading CSV: {str(e)}")

    return features


def _create_example_selection_form(panel_key: str) -> Dict[str, float]:
    """Create example feature selection form."""
    from .model_utils import get_feature_examples

    examples = get_feature_examples()
    example_set = st.selectbox(
        "Select Example:", list(examples.keys()), key=f"{panel_key}_example_select"
    )
    features = examples[example_set]

    st.markdown("**Example Features:**")
    feature_df = pd.DataFrame([features]).T.reset_index()
    feature_df.columns = ["Feature", "Value"]
    st.dataframe(feature_df, use_container_width=True, height=300)

    return features


def display_prediction_results(result: Dict[str, Any], model_info: Dict[str, Any]) -> None:
    """Display prediction results in a standardized format."""
    # Main prediction value with improved formatting
    pred_value = result["prediction"]
    if "cost" in result.get("model_name", "").lower():
        st.metric("Predicted Cost", f"${pred_value:,.2f}")
    elif isinstance(pred_value, (int, float)):
        st.metric("Prediction", f"{pred_value:.4f}")
    else:
        st.metric("Prediction", str(pred_value))

    # Model performance info
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model Version", result.get("model_version", "Unknown"))
    with col2:
        st.metric("Prediction Time", f"{result.get('prediction_time_ms', 0):.1f}ms")

    # Features used
    with st.expander("Features Used"):
        features_df = pd.DataFrame(
            list(result["features_used"].items()), columns=["Feature", "Value"]
        )
        st.dataframe(features_df, use_container_width=True)

    # Model details
    with st.expander("Model Details"):
        model_details = {
            "Model Name": result.get("model_name", "Unknown"),
            "Model Version": result.get("model_version", "Unknown"),
            "Model Stage": result.get("model_stage", "Unknown"),
            "Source": "MLflow Registry (via API)",
        }
        model_df = pd.DataFrame(list(model_details.items()), columns=["Property", "Value"])
        # Fix PyArrow serialization by ensuring consistent data types
        model_df["Value"] = model_df["Value"].astype(str)
        st.dataframe(model_df, use_container_width=True)


def create_training_controls(tasks: List[str], descriptions: Dict[str, str]) -> tuple[str, int]:
    """Create standardized training controls."""
    col1, col2 = st.columns(2)

    with col1:
        task = st.selectbox("Select Task", tasks)
        sample_size = st.selectbox("Training Sample Size", [5000, 10000, 50000, "All"])

    with col2:
        st.write("**Task Descriptions:**")
        if task in descriptions:
            st.info(descriptions[task])

    sample_rows = None if sample_size == "All" else sample_size
    return task, sample_rows


def display_model_results(mlflow_experiment_name: str = "default") -> None:
    """Display trained model results from MLflow in a standardized format."""
    import mlflow
    from core.config.settings import get_settings

    # Set up MLflow
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    try:
        # Get experiment
        experiment = mlflow.get_experiment_by_name(mlflow_experiment_name)
        if not experiment:
            st.info(f"No MLflow experiment '{mlflow_experiment_name}' found.")
            return

        # Get recent runs with metrics
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="status = 'FINISHED'",
            order_by=["start_time DESC"],
            max_results=50,
        )

        if runs.empty:
            st.info("No completed training runs found. Train a model to see results here.")
            return

        # Group by task
        tasks = runs["tags.task"].dropna().unique()
        if not any(tasks):
            st.info("No task-tagged runs found.")
            return

        selected_task = st.selectbox("Select Task", sorted(tasks))

        if selected_task:
            task_runs = runs[runs["tags.task"] == selected_task].head(10)

            if not task_runs.empty:
                selected_run_id = st.selectbox(
                    "Select Run",
                    task_runs["run_id"].tolist(),
                    format_func=lambda x: f"{x[:8]} - {task_runs[task_runs['run_id']==x]['start_time'].iloc[0]}",
                )

                if selected_run_id:
                    selected_run = task_runs[task_runs["run_id"] == selected_run_id].iloc[0]

                    # Display metrics
                    metrics = {}
                    for col in selected_run.index:
                        if col.startswith("metrics."):
                            metric_name = col.replace("metrics.", "")
                            metrics[metric_name] = selected_run[col]

                    if metrics:
                        st.write(f"**{selected_task.replace('_', ' ').title()} Performance:**")

                        # Display key metrics
                        if "mae_dollars" in metrics:
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("MAE", f"${metrics['mae_dollars']:,.0f}")
                            with col2:
                                if "r2_dollars" in metrics:
                                    st.metric("R² Score", f"{metrics['r2_dollars']:.3f}")
                            with col3:
                                if "n_valid_records" in metrics:
                                    st.metric("Training Records", f"{metrics['n_valid_records']:,}")

                        # Full metrics
                        with st.expander("View All Metrics"):
                            st.json(metrics)

                        # Run details
                        with st.expander("Run Details"):
                            st.write(f"**Run ID:** {selected_run_id}")
                            st.write(f"**Start Time:** {selected_run['start_time']}")
                            if "tags.data_source" in selected_run:
                                st.write(f"**Data Source:** {selected_run['tags.data_source']}")
                    else:
                        st.info("No metrics found for this run.")

    except Exception as e:
        st.error(f"Error loading MLflow data: {e}")
        st.info("Make sure MLflow server is running: `make mlflow-server`")
