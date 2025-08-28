"""
Shared chart and visualization utilities for Streamlit panels.

Common chart creation and styling functions.
"""

from __future__ import annotations
import pandas as pd
import altair as alt
import streamlit as st
from typing import Optional, Dict, Any, List


def create_metrics_chart(data: List[Dict[str, Any]], chart_type: str = "line") -> alt.Chart:
    """Create a standardized metrics chart."""
    if not data:
        return alt.Chart().mark_text(text="No data available")
    
    df = pd.DataFrame(data)
    
    if chart_type == "line":
        chart = alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("timestamp:T", title="Time"),
            y=alt.Y("value:Q", title="Value"),
            tooltip=["timestamp:T", "value:Q", "metric:N"]
        )
    elif chart_type == "bar":
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X("metric:N", title="Metric"),
            y=alt.Y("value:Q", title="Value"),
            color=alt.Color("metric:N", legend=None),
            tooltip=["metric:N", "value:Q"]
        )
    else:
        chart = alt.Chart(df).mark_circle(size=100).encode(
            x=alt.X("x:Q"),
            y=alt.Y("y:Q"),
            tooltip=["x:Q", "y:Q"]
        )
    
    return chart.properties(width=600, height=400)


def create_cost_distribution_chart(costs: pd.Series, title: str = "Cost Distribution") -> Optional[alt.Chart]:
    """Create a cost distribution histogram."""
    try:
        # Clean and prepare data
        clean_costs = costs.dropna()
        clean_costs = clean_costs[clean_costs > 0]
        
        if len(clean_costs) == 0:
            return None
            
        # Create chart
        chart = alt.Chart(pd.DataFrame({"cost": clean_costs})).mark_bar().encode(
            alt.X("cost:Q", bin=alt.Bin(maxbins=50), title="Total Cost ($)"),
            alt.Y("count()", title="Count"),
            color=alt.value("#1f77b4")
        ).properties(
            title=title,
            width=600,
            height=300
        )
        
        return chart
    except Exception:
        return None


def create_scatter_chart(df: pd.DataFrame, x_col: str, y_col: str, 
                        title: str = "Scatter Plot", sample_size: int = 5000) -> Optional[alt.Chart]:
    """Create a scatter plot with sampling for performance."""
    try:
        # Clean data
        plot_df = df[[x_col, y_col]].dropna()
        
        if len(plot_df) == 0:
            return None
            
        # Sample for performance
        if len(plot_df) > sample_size:
            plot_df = plot_df.sample(sample_size)
        
        # Create chart
        chart = alt.Chart(plot_df).mark_circle(opacity=0.6, size=30).encode(
            x=alt.X(f"{x_col}:Q", title=x_col.replace("_", " ").title()),
            y=alt.Y(f"{y_col}:Q", title=y_col.replace("_", " ").title()),
            tooltip=[f"{x_col}:Q", f"{y_col}:Q"]
        ).properties(
            title=title,
            width=600,
            height=400
        )
        
        return chart
    except Exception:
        return None


def create_prediction_timeline_chart(predictions: List[Dict[str, Any]]) -> Optional[alt.Chart]:
    """Create a timeline chart for predictions."""
    try:
        if not predictions:
            return None
            
        df = pd.DataFrame(predictions)
        
        if "timestamp" not in df.columns or "prediction" not in df.columns:
            return None
            
        chart = alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("timestamp:T", title="Time"),
            y=alt.Y("prediction:Q", title="Prediction Value"),
            tooltip=["timestamp:T", "prediction:Q"]
        ).properties(
            title="Prediction Values Over Time",
            width=600,
            height=300
        )
        
        return chart
    except Exception:
        return None


def display_chart_with_container(chart: Optional[alt.Chart], title: str, height: int = 400) -> None:
    """Display a chart with consistent container styling."""
    if chart is None:
        st.info(f"No data available for {title}")
        return
        
    st.markdown(f"### {title}")
    st.altair_chart(chart, use_container_width=True)
    st.markdown("---")