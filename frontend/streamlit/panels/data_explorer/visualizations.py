from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def render_visualizations(df: pd.DataFrame) -> None:
    st.subheader("Interactive Visualizations")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    all_cols = df.columns.tolist()
    
    viz_type = st.selectbox(
        "Select Visualization Type:",
        ["Correlation Heatmap", "Scatter Plot", "Bar Chart", "Line Chart", "Pair Plot"]
    )
    
    if viz_type == "Correlation Heatmap" and len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", 
                       title="Correlation Heatmap", color_continuous_scale="RdBu")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
        
    elif viz_type == "Scatter Plot" and len(numeric_cols) >= 2:
        col1, col2, col3 = st.columns(3)
        with col1:
            x_col = st.selectbox("X-axis:", numeric_cols)
        with col2:
            y_col = st.selectbox("Y-axis:", [col for col in numeric_cols if col != x_col])
        with col3:
            color_col = st.selectbox("Color by:", ["None"] + categorical_cols)
        
        color_param = color_col if color_col != "None" else None
        fig = px.scatter(df.sample(min(1000, len(df))), x=x_col, y=y_col, color=color_param,
                        title=f"{x_col} vs {y_col}")
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
    elif viz_type == "Bar Chart" and categorical_cols:
        cat_col = st.selectbox("Select categorical column:", categorical_cols)
        value_counts = df[cat_col].value_counts().head(20)
        
        fig = px.bar(x=value_counts.index, y=value_counts.values,
                    title=f"Distribution of {cat_col}",
                    labels={"x": cat_col, "y": "Count"})
        fig.update_layout(height=500, xaxis_tickangle=45)
        st.plotly_chart(fig, use_container_width=True)
        
    elif viz_type == "Line Chart" and numeric_cols:
        y_cols = st.multiselect("Select columns for line chart:", numeric_cols, default=numeric_cols[:3])
        if y_cols:
            fig = go.Figure()
            for col in y_cols:
                fig.add_trace(go.Scatter(y=df[col].head(100), mode='lines', name=col))
            fig.update_layout(title="Line Chart", height=500)
            st.plotly_chart(fig, use_container_width=True)
            
    elif viz_type == "Pair Plot" and len(numeric_cols) >= 2:
        selected_cols = st.multiselect("Select columns for pair plot:", numeric_cols, 
                                     default=numeric_cols[:4])
        if len(selected_cols) >= 2:
            sample_size = min(500, len(df))
            df_sample = df[selected_cols].sample(sample_size)
            fig = px.scatter_matrix(df_sample, title="Pair Plot")
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)