from __future__ import annotations
import streamlit as st
import pandas as pd
import altair as alt
from datetime import datetime
from . import register_panel

try:
    from core.database import SessionLocal, Prediction
except Exception:
    SessionLocal = None
    Prediction = None


@register_panel("Database Analytics")
def panel_database_analytics() -> None:
    """Database analytics panel showing prediction logs and model performance."""
    st.title("Database Analytics")

    if SessionLocal is None:
        st.error("Database not available. Make sure you've run database migrations.")
        st.code("make db-upgrade")
        return

    # Create database session
    db = SessionLocal()

    try:
        # Tabs for different analytics
        tab1, tab2, tab3 = st.tabs(["Predictions", "Experiments", "Performance"])

        with tab1:
            st.subheader("Recent Predictions")

            # Query recent predictions
            recent_predictions = (
                db.query(Prediction).order_by(Prediction.created_at.desc()).limit(100).all()
            )

            if not recent_predictions:
                st.info(
                    "No predictions logged yet. Use the Model Inference panel to make predictions!"
                )
            else:
                # Convert to DataFrame for display
                pred_data = []
                for pred in recent_predictions:
                    # Handle different prediction types
                    prediction_display = pred.prediction
                    if isinstance(pred.prediction, (int, float)):
                        prediction_display = round(pred.prediction, 2)

                    pred_data.append(
                        {
                            "ID": pred.id,
                            "Prediction": prediction_display,
                            "Model": pred.model_name or "unknown",
                            "Time (ms)": round(pred.prediction_time_ms or 0, 1),
                            "Created": pred.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                            "Features": len(pred.features) if pred.features else 0,
                        }
                    )

                df = pd.DataFrame(pred_data)
                st.dataframe(df, use_container_width=True)

                # Summary statistics
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Predictions", len(recent_predictions))

                with col2:
                    avg_time = sum(p.prediction_time_ms or 0 for p in recent_predictions) / len(
                        recent_predictions
                    )
                    st.metric("Avg Response Time", f"{avg_time:.1f}ms")

                with col3:
                    predictions_today = len(
                        [
                            p
                            for p in recent_predictions
                            if p.created_at.date() == datetime.now().date()
                        ]
                    )
                    st.metric("Predictions Today", predictions_today)

                with col4:
                    # Only show average for numeric predictions
                    numeric_preds = [
                        p.prediction
                        for p in recent_predictions
                        if isinstance(p.prediction, (int, float))
                    ]
                    if numeric_preds:
                        avg_pred = sum(numeric_preds) / len(numeric_preds)
                        st.metric("Avg Prediction", f"{avg_pred:.2f}")
                    else:
                        st.metric("Prediction Types", "Mixed/Non-numeric")

                # Prediction timeline chart (only for numeric predictions)
                numeric_predictions = [
                    p for p in recent_predictions if isinstance(p.prediction, (int, float))
                ]
                if len(numeric_predictions) > 1:
                    st.subheader("Prediction Timeline")

                    chart_data = pd.DataFrame(
                        [
                            {
                                "timestamp": pred.created_at,
                                "prediction": pred.prediction,
                                "response_time": pred.prediction_time_ms or 0,
                            }
                            for pred in numeric_predictions[-50:]
                        ]
                    )  # Last 50 numeric predictions

                    # Prediction values over time
                    line_chart = (
                        alt.Chart(chart_data)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("timestamp:T", title="Time"),
                            y=alt.Y("prediction:Q", title="Prediction Value"),
                            tooltip=["timestamp:T", "prediction:Q", "response_time:Q"],
                        )
                        .properties(title="Prediction Values Over Time", width=700, height=300)
                    )

                    st.altair_chart(line_chart, use_container_width=True)
                elif len(recent_predictions) > 1:
                    st.info(
                        "Timeline chart requires numeric predictions. Your predictions contain non-numeric values."
                    )

        with tab2:
            st.subheader("Training Experiments")

            st.info(
                "Experiment tracking is handled by MLflow. Run `make mlflow-server` to view experiments."
            )

            # Show MLflow integration status
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Open MLflow UI", type="primary"):
                    try:
                        from core.config.settings import get_settings

                        mlflow_url = get_settings().mlflow_ui_url
                    except ImportError:
                        mlflow_url = "http://localhost:5000"
                    st.markdown(f"**MLflow UI**: [{mlflow_url}]({mlflow_url})")

            with col2:
                st.info("💡 Start MLflow with `make mlflow-server`")

        with tab3:
            st.subheader("Model Performance")

            # Model performance is currently tracked via MLflow
            st.info(
                "Model performance metrics are available in MLflow. Model artifacts are stored in MLflow registry."
            )

            try:
                from core.ml.model import list_available_models

                models = list_available_models()
                if models:
                    st.markdown("### Available Models")

                    model_data = []
                    for model in models:
                        model_data.append(
                            {
                                "Name": model["name"],
                                "Version": model["version"],
                                "Stage": model["stage"],
                                "Status": model["status"],
                            }
                        )

                    df = pd.DataFrame(model_data)
                    st.dataframe(df, use_container_width=True)

                    st.markdown("### Performance Metrics")
                    st.info("View detailed model metrics and comparisons in MLflow UI")

                else:
                    st.warning(
                        "No models found in MLflow registry. Train and register a model first."
                    )

            except Exception as e:
                st.error(f"Could not load model information: {e}")

            st.info(
                "Model performance metrics are available in MLflow. Run `make mlflow-server` to access detailed metrics."
            )

    except Exception as e:
        st.error(f"Database error: {str(e)}")
        st.info("Make sure the database is properly initialized with `make db-upgrade`")

    finally:
        db.close()

    # Database information
    with st.sidebar:
        st.markdown("### Database Info")

        try:
            from core.config.settings import get_settings

            settings = get_settings()

            if settings.database_url.startswith("sqlite"):
                st.info("Using SQLite database")
                st.code(settings.database_url)
            else:
                st.info("Using external database")
                # Don't show full URL for security
                st.code("External database configured")

        except Exception:
            st.warning("Could not load database configuration")

        st.markdown("### Quick Actions")
        if st.button("Refresh Data"):
            st.rerun()

        st.markdown(
            """
        ### Tips
        - **Predictions**: Make API calls to see real-time data
        - **Experiments**: Train models to populate experiment data  
        - **Performance**: Deploy models to track performance metrics
        """
        )
