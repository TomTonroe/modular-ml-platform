from __future__ import annotations
import streamlit as st
from .. import register_panel
from .data_loading import render_data_loading_section
from .quality_analysis import render_simplified_overview, render_interactive_statistical_dashboard
from .visualizations import render_visualizations


@register_panel("Data Explorer")
def panel_data_explorer() -> None:
    st.title("Data Explorer")
    
    if "explorer_df" not in st.session_state:
        st.session_state.explorer_df = None
    
    render_data_loading_section()
    st.divider()
    
    df = st.session_state.explorer_df
    
    if df is not None and not df.empty:
        tab1, tab2, tab3 = st.tabs([
            "Dataset Overview", 
            "Column Statistics", 
            "Data Visualization"
        ])
        
        with tab1:
            render_simplified_overview(df)
        
        with tab2:
            render_interactive_statistical_dashboard(df)
        
        with tab3:
            render_visualizations(df)
    else:
        st.info("Upload a CSV, Excel, or JSON file to begin data analysis.")