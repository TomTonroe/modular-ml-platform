"""
SPARCS Healthcare Models - focused on healthcare-specific training and analytics.

Main panel orchestration and registration.
"""

from __future__ import annotations
import streamlit as st
from .. import register_panel
from .training import render_training_tab
from .analytics import render_analytics_tab


@register_panel("Healthcare Models")
def panel_sparcs_dashboard() -> None:
    """Healthcare-specific model training and analytics for SPARCS data."""

    st.title("Healthcare Models")
    st.markdown(
        "Healthcare-specific model training and analytics • *Use Data Explorer for general data analysis*"
    )

    st.info(
        "**Framework Separation**: For data exploration, use the universal Data Explorer panel. This panel focuses on healthcare-specific model training and domain insights."
    )

    # Create tabs
    tabs = st.tabs(["Model Training", "Healthcare Analytics"])

    with tabs[0]:
        render_training_tab()

    with tabs[1]:
        render_analytics_tab()
