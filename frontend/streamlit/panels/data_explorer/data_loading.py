from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np
import requests
from typing import Optional

try:
    from core.config.settings import get_settings
    API_URL = get_settings().api_url
except ImportError:
    API_URL = "http://localhost:8000"


def generate_sample_data() -> pd.DataFrame:
    np.random.seed(42)
    return pd.DataFrame({
        'feature_1': np.random.randn(100),
        'feature_2': np.random.randn(100),
        'category': np.random.choice(['A', 'B', 'C'], 100)
    })


def load_data_from_api(endpoint: str) -> Optional[pd.DataFrame]:
    try:
        response = requests.get(f"{API_URL}{endpoint}", timeout=10)
        if response.status_code == 200:
            data = response.json()
            return pd.DataFrame(data)
        else:
            st.error(f"API Error: {response.status_code}")
            return None
    except Exception as e:
        st.error(f"Failed to load data from API: {e}")
        return None


def remove_outliers_smart(df: pd.DataFrame, columns: list[str], method: str = "IQR") -> pd.DataFrame:
    df_clean = df.copy()
    
    for col in columns:
        col_data = df_clean[col].dropna()
        if len(col_data) < 10:  # Skip if too few values
            continue
            
        if method == "IQR":
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            mask = (df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
            
        elif method == "Z-Score":
            z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / df_clean[col].std())
            mask = z_scores <= 3  # Remove if |z-score| > 3
            
        elif method == "Percentile":
            lower_bound = col_data.quantile(0.05)
            upper_bound = col_data.quantile(0.95)
            mask = (df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
        
        else:
            continue
            
        df_clean = df_clean[mask | df_clean[col].isna()]  # Keep NaN values
    
    return df_clean


def stratified_sample(df: pd.DataFrame, sample_size: int, stratify_col: str) -> pd.DataFrame:
    if stratify_col not in df.columns:
        return df.sample(sample_size, random_state=42)
    
    # Calculate proportions
    proportions = df[stratify_col].value_counts(normalize=True)
    
    sampled_dfs = []
    for value, prop in proportions.items():
        subset = df[df[stratify_col] == value]
        n_samples = min(int(sample_size * prop), len(subset))
        if n_samples > 0:
            sampled_dfs.append(subset.sample(n_samples, random_state=42))
    
    if sampled_dfs:
        return pd.concat(sampled_dfs, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    else:
        return df.sample(min(sample_size, len(df)), random_state=42)


def systematic_sample(df: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if sample_size >= len(df):
        return df
    
    step = len(df) // sample_size
    indices = range(0, len(df), step)[:sample_size]
    return df.iloc[list(indices)].reset_index(drop=True)


def render_data_filtering_section(df: pd.DataFrame) -> pd.DataFrame:
    st.markdown("### Data Filtering & Sampling")
    
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    
    with filter_col1:
        # Column filtering
        if st.checkbox("Filter columns"):
            selected_cols = st.multiselect("Select columns:", df.columns.tolist(), default=df.columns.tolist()[:10])
            if selected_cols:
                original_shape = df.shape
                df = df[selected_cols]
                st.success(f"Filtered columns: {original_shape[1]} → {len(selected_cols)}")
    
    with filter_col2:
        # Smart outlier removal
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols and st.checkbox("Remove outliers"):
            outlier_method = st.selectbox("Method:", ["IQR", "Z-Score", "Percentile"])
            outlier_cols = st.multiselect("Apply to columns:", numeric_cols, default=numeric_cols[:3])
            
            if outlier_cols:
                original_len = len(df)
                df = remove_outliers_smart(df, outlier_cols, method=outlier_method)
                removed = original_len - len(df)
                if removed > 0:
                    st.success(f"Removed {removed:,} outlier rows ({removed/original_len*100:.1f}%)")
    
    with filter_col3:
        # Smart sampling
        if len(df) > 1000 and st.checkbox("Smart sampling"):
            sampling_method = st.selectbox("Sampling method:", ["Random", "Stratified", "Systematic"])
            sample_size = st.number_input("Sample size:", min_value=100, max_value=len(df), value=min(1000, len(df)), step=100)
            
            # Stratification column for stratified sampling
            if sampling_method == "Stratified":
                cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
                if cat_cols:
                    strat_col = st.selectbox("Stratify by:", cat_cols)
                    df = stratified_sample(df, sample_size, strat_col)
                else:
                    df = df.sample(sample_size, random_state=42)
            elif sampling_method == "Systematic":
                df = systematic_sample(df, sample_size)
            else:
                df = df.sample(sample_size, random_state=42)
            
            st.success(f"Sampled {len(df):,} rows using {sampling_method.lower()} sampling")
    
    return df


def render_data_loading_section() -> None:
    with st.container():
        st.subheader("Load Data")
        
        # Data source selection
        data_source = st.selectbox(
            "Data Source:",
            ["Upload File", "API Endpoint", "Sample Data"]
        )
        
        if data_source == "Upload File":
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                uploaded_file = st.file_uploader(
                    "Choose a file",
                    type=["csv", "xlsx", "xls", "json"],
                    help="Upload CSV, Excel, or JSON file"
                )
            
            with col2:
                # Sample size option right next to file upload
                use_sample = st.checkbox("Limit rows", value=False, help="Only load first N rows")
                if use_sample:
                    sample_size = st.number_input("Max rows:", min_value=100, max_value=1000000, value=10000, step=1000)
                else:
                    sample_size = None
            
            with col3:
                if st.session_state.explorer_df is not None:
                    if st.button("Clear Data"):
                        st.session_state.explorer_df = None
                        st.rerun()
            
            if uploaded_file is not None:
                try:
                    if uploaded_file.name.endswith('.csv'):
                        df = pd.read_csv(uploaded_file, nrows=sample_size)
                    elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                        df = pd.read_excel(uploaded_file, nrows=sample_size)
                    elif uploaded_file.name.endswith('.json'):
                        df = pd.read_json(uploaded_file)
                        if sample_size and len(df) > sample_size:
                            df = df.head(sample_size)
                    
                    st.session_state.explorer_df = df
                    sample_text = f" (first {len(df)} rows)" if sample_size else ""
                    st.success(f"Loaded {len(df)} rows, {len(df.columns)} columns{sample_text}")
                    
                except Exception as e:
                    st.error(f"Error loading file: {e}")
        
        elif data_source == "API Endpoint":
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                api_endpoint = st.text_input("API Endpoint:", placeholder="/api/v1/data")
            
            with col2:
                use_sample = st.checkbox("Limit rows", value=False)
                if use_sample:
                    sample_size = st.number_input("Max rows:", min_value=100, max_value=1000000, value=10000, step=1000)
                else:
                    sample_size = None
                
                if st.button("Load from API"):
                    if api_endpoint:
                        with st.spinner("Loading from API..."):
                            df = load_data_from_api(api_endpoint)
                            if df is not None:
                                if sample_size and len(df) > sample_size:
                                    df = df.head(sample_size)
                                st.session_state.explorer_df = df
                                sample_text = f" (first {len(df)} rows)" if sample_size else ""
                                st.success(f"Loaded {len(df)} rows from API{sample_text}")
                    else:
                        st.error("Please enter an API endpoint")
            
            with col3:
                if st.session_state.explorer_df is not None:
                    if st.button("Clear Data"):
                        st.session_state.explorer_df = None
                        st.rerun()
        
        elif data_source == "Sample Data":
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                if st.button("Load Sample"):
                    with st.spinner("Loading sample data..."):
                        df = generate_sample_data()
                        st.session_state.explorer_df = df
                        st.success("Loaded sample data")
            
            with col3:
                if st.session_state.explorer_df is not None:
                    if st.button("Clear Data"):
                        st.session_state.explorer_df = None
                        st.rerun()
    
    # Enhanced filtering section (only show if data is loaded)
    if st.session_state.explorer_df is not None and not st.session_state.explorer_df.empty:
        st.session_state.explorer_df = render_data_filtering_section(st.session_state.explorer_df)