"""
Healthcare analytics functionality for SPARCS data.

Handles metrics display, visualizations, and domain-specific insights.
"""

from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np
from ..shared import (
    display_chart_with_container,
    create_cost_distribution_chart,
    create_scatter_chart,
)

try:
    from data.sparcs_loader import load_sparcs_csv
except Exception:
    load_sparcs_csv = None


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


def _calculate_healthcare_metrics(df: pd.DataFrame) -> list[dict]:
    """Calculate key healthcare metrics for display."""
    metrics_data = []

    # Average Cost
    try:
        if "Total Costs" in df.columns:
            costs = pd.to_numeric(df["Total Costs"], errors="coerce")
            avg_cost = costs.mean()
            if pd.notna(avg_cost):
                metrics_data.append({"title": "Average Cost", "value": f"${avg_cost:,.0f}"})
            else:
                metrics_data.append({"title": "Average Cost", "value": "N/A"})
        else:
            metrics_data.append({"title": "Average Cost", "value": "N/A"})
    except Exception:
        metrics_data.append({"title": "Average Cost", "value": "Error"})

    # Median Length of Stay
    try:
        if "Length of Stay" in df.columns:
            los = pd.to_numeric(df["Length of Stay"], errors="coerce")
            median_los = los.median()
            if pd.notna(median_los):
                metrics_data.append(
                    {
                        "title": "Median LOS",
                        "value": f"{median_los:.1f} days",
                    }
                )
            else:
                metrics_data.append({"title": "Median LOS", "value": "N/A"})
        else:
            metrics_data.append({"title": "Median LOS", "value": "N/A"})
    except Exception:
        metrics_data.append({"title": "Median LOS", "value": "Error"})

    # High Severity Cases
    try:
        if "APR Severity of Illness Code" in df.columns:
            severity = pd.to_numeric(df["APR Severity of Illness Code"], errors="coerce")
            high_severity = (severity >= 3).mean() * 100
            if pd.notna(high_severity):
                metrics_data.append(
                    {
                        "title": "High Severity",
                        "value": f"{high_severity:.1f}%",
                    }
                )
            else:
                metrics_data.append({"title": "High Severity", "value": "N/A"})
        else:
            metrics_data.append({"title": "High Severity", "value": "N/A"})
    except Exception:
        metrics_data.append({"title": "High Severity", "value": "Error"})

    # Emergency Admissions
    try:
        if "Type of Admission" in df.columns:
            emergency_pct = (df["Type of Admission"] == "Emergency").mean() * 100
            if pd.notna(emergency_pct):
                metrics_data.append(
                    {
                        "title": "Emergency Admissions",
                        "value": f"{emergency_pct:.1f}%",
                    }
                )
            else:
                metrics_data.append({"title": "Emergency Admissions", "value": "N/A"})
        else:
            metrics_data.append({"title": "Emergency Admissions", "value": "N/A"})
    except Exception:
        metrics_data.append({"title": "Emergency Admissions", "value": "Error"})

    return metrics_data


def _create_cost_distribution_visualization(df: pd.DataFrame) -> None:
    """Create cost distribution chart."""
    try:
        if "Total Costs" not in df.columns:
            st.info("**No Cost Data**: Total Costs column not found in data.")
            return

        costs = pd.to_numeric(df["Total Costs"], errors="coerce").dropna()
        costs = costs[costs > 0]  # Remove zero costs

        if len(costs) == 0:
            st.info("**No Data**: No valid cost data found for visualization.")
            return

        # Use shared chart helper
        chart = create_cost_distribution_chart(costs, "Distribution of Total Costs")
        if chart:
            display_chart_with_container(chart, "Healthcare Cost Distribution", height=400)
        else:
            st.info("**No Data**: No valid cost data found for visualization.")

    except Exception as e:
        st.error(f"**Chart Error**: Error creating cost distribution chart: {e}")


def _create_los_cost_analysis(df: pd.DataFrame) -> None:
    """Create length of stay vs cost analysis."""
    try:
        required_cols = ["Length of Stay", "Total Costs"]
        if not all(col in df.columns for col in required_cols):
            st.info(f"**Missing Data**: Required columns {required_cols} not found in data.")
            return

        # Convert to numeric with error handling
        los_numeric = pd.to_numeric(df["Length of Stay"], errors="coerce")
        costs_numeric = pd.to_numeric(df["Total Costs"], errors="coerce")

        # Create clean dataframe
        viz_data = pd.DataFrame({"Length_of_Stay": los_numeric, "Total_Costs": costs_numeric})

        # Filter reasonable ranges and remove nulls
        viz_data = viz_data.dropna()
        viz_data = viz_data[
            (viz_data["Length_of_Stay"] <= 30)
            & (viz_data["Length_of_Stay"] > 0)
            & (viz_data["Total_Costs"] > 0)
        ]

        if len(viz_data) == 0:
            st.info("**No Data**: No valid data found for LOS vs Cost visualization.")
            return

        # Use shared chart helper
        chart = create_scatter_chart(
            viz_data,
            "Length_of_Stay",
            "Total_Costs",
            "Length of Stay vs Total Costs",
            sample_size=5000,
        )

        if chart:
            display_chart_with_container(chart, "Length of Stay vs Cost Correlation", height=450)
        else:
            st.info("**No Data**: No valid data found for LOS vs Cost visualization.")

    except Exception as e:
        st.error(f"**Chart Error**: Error creating LOS vs Cost chart: {e}")


def render_analytics_tab() -> None:
    """Render the healthcare analytics tab."""
    st.header("Analytics Dashboard")
    st.caption("Key insights and visualizations from SPARCS healthcare data")

    df = _cached_sparcs_load("", 10000, True, False)

    if df is None:
        st.warning("**No Data Available**: No data available for analytics.")
        return

    # Key metrics with modern cards
    st.markdown("### Key Healthcare Metrics")
    metrics_data = _calculate_healthcare_metrics(df)
    # Display metrics in grid using Streamlit columns
    cols = st.columns(4)
    for i, metric in enumerate(metrics_data):
        with cols[i % 4]:
            st.metric(
                label=metric.get("title", ""),
                value=metric.get("value", ""),
                delta=metric.get("delta"),
            )

    # Cost distribution chart
    st.markdown("### Cost Distribution Analysis")
    _create_cost_distribution_visualization(df)

    # Length of stay vs cost analysis
    st.markdown("### Length of Stay vs Cost Analysis")
    _create_los_cost_analysis(df)
