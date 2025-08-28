from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List


def smart_column_profiling(df: pd.DataFrame) -> Dict[str, Dict]:
    profiles = {}
    
    for col in df.columns:
        col_data = df[col].dropna()
        if len(col_data) == 0:
            continue
            
        profile = {
            'pandas_type': str(df[col].dtype),
            'missing_count': df[col].isnull().sum(),
            'missing_pct': (df[col].isnull().sum() / len(df)) * 100,
            'unique_count': df[col].nunique(),
            'unique_pct': (df[col].nunique() / len(df)) * 100,
        }
        
        # Smart type detection
        if pd.api.types.is_numeric_dtype(col_data):
            profile['smart_type'] = 'numeric'
            profile['min'] = col_data.min()
            profile['max'] = col_data.max()
            profile['mean'] = col_data.mean()
            profile['std'] = col_data.std()
            profile['skewness'] = col_data.skew()
            
            # Check if could be categorical (low cardinality numeric)
            if profile['unique_count'] <= 10 and profile['unique_count'] < len(df) * 0.05:
                profile['smart_type'] = 'numeric_categorical'
                # Add categorical fields for numeric_categorical
                profile['most_frequent'] = col_data.mode().iloc[0] if len(col_data.mode()) > 0 else 'N/A'
                profile['most_frequent_count'] = col_data.value_counts().iloc[0] if len(col_data.value_counts()) > 0 else 0
                
        elif pd.api.types.is_datetime64_any_dtype(col_data):
            profile['smart_type'] = 'datetime'
            profile['min_date'] = col_data.min()
            profile['max_date'] = col_data.max()
            profile['date_range'] = str(col_data.max() - col_data.min())
            
        else:
            # Text/Object analysis
            profile['smart_type'] = 'categorical'
            profile['most_frequent'] = col_data.mode().iloc[0] if len(col_data.mode()) > 0 else 'N/A'
            profile['most_frequent_count'] = col_data.value_counts().iloc[0] if len(col_data.value_counts()) > 0 else 0
            
            # Check average length for text detection
            avg_length = col_data.astype(str).str.len().mean()
            if avg_length > 50:
                profile['smart_type'] = 'text'
                profile['avg_text_length'] = avg_length
                profile['max_text_length'] = col_data.astype(str).str.len().max()
            
            # High cardinality detection
            if profile['unique_pct'] > 90:
                profile['smart_type'] = 'identifier'
            elif profile['unique_count'] > 50:
                profile['smart_type'] = 'high_cardinality'
        
        # Data quality scoring
        completeness_score = 100 - profile['missing_pct']
        uniqueness_score = min(100, profile['unique_pct'] * 2)  # Penalize low uniqueness for identifiers
        
        if profile['smart_type'] == 'identifier':
            quality_score = (completeness_score + uniqueness_score) / 2
        else:
            quality_score = completeness_score
            
        profile['quality_score'] = round(quality_score, 1)
        
        profiles[col] = profile
    
    return profiles


def calculate_dataset_health_score(df: pd.DataFrame, profiles: Dict[str, Dict]) -> float:
    scores = []
    
    # Completeness score
    total_cells = len(df) * len(df.columns)
    missing_cells = df.isnull().sum().sum()
    completeness = ((total_cells - missing_cells) / total_cells) * 100 if total_cells > 0 else 0
    scores.append(completeness)
    
    # Column quality average
    col_quality_avg = np.mean([profile['quality_score'] for profile in profiles.values()])
    scores.append(col_quality_avg)
    
    # Duplicate penalty
    duplicate_pct = (df.duplicated().sum() / len(df)) * 100 if len(df) > 0 else 0
    duplicate_score = max(0, 100 - duplicate_pct * 2)  # Heavy penalty for duplicates
    scores.append(duplicate_score)
    
    # Type diversity bonus
    unique_types = len(set(profile['smart_type'] for profile in profiles.values()))
    type_diversity_score = min(100, unique_types * 20)  # Bonus for diverse column types
    scores.append(type_diversity_score)
    
    return round(np.mean(scores), 1)


def detect_anomalies(df: pd.DataFrame, profiles: Dict[str, Dict]) -> Dict[str, List]:
    anomalies = {
        'outliers': [],
        'patterns': [],
        'inconsistencies': []
    }
    
    # Outlier detection for numeric columns
    for col, profile in profiles.items():
        if profile['smart_type'] == 'numeric':
            col_data = df[col].dropna()
            if len(col_data) > 10:  # Need enough data
                # IQR method
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]
                
                if len(outliers) > 0:
                    outlier_pct = (len(outliers) / len(col_data)) * 100
                    anomalies['outliers'].append({
                        'column': col,
                        'count': len(outliers),
                        'percentage': outlier_pct,
                        'method': 'IQR',
                        'bounds': (lower_bound, upper_bound)
                    })
    
    # Pattern detection
    for col, profile in profiles.items():
        # High missing data pattern
        if profile['missing_pct'] > 50:
            anomalies['patterns'].append({
                'type': 'High Missing Data',
                'column': col,
                'value': f"{profile['missing_pct']:.1f}%",
                'severity': 'high'
            })
        
        # Extremely skewed data
        if profile['smart_type'] == 'numeric' and abs(profile.get('skewness', 0)) > 3:
            anomalies['patterns'].append({
                'type': 'Extreme Skewness',
                'column': col,
                'value': f"{profile['skewness']:.2f}",
                'severity': 'medium'
            })
        
        # Single value dominance
        if profile['smart_type'] in ['categorical', 'text'] and len(df) > 0:
            most_frequent_pct = (profile['most_frequent_count'] / len(df)) * 100
            if most_frequent_pct > 95:
                anomalies['patterns'].append({
                    'type': 'Single Value Dominance',
                    'column': col,
                    'value': f"{most_frequent_pct:.1f}%",
                    'severity': 'medium'
                })
    
    return anomalies


def get_correlation_insights(df: pd.DataFrame, profiles: Dict[str, Dict]) -> Dict[str, List]:
    insights = {
        'strong_positive': [],
        'strong_negative': [],
        'weak_correlations': [],
        'interesting_pairs': []
    }
    
    numeric_cols = [col for col, profile in profiles.items() if profile['smart_type'] == 'numeric']
    
    if len(numeric_cols) > 1:
        try:
            corr_matrix = df[numeric_cols].corr()
            
            # Find all correlations
            correlations = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                    corr_val = corr_matrix.iloc[i, j]
                    if not pd.isna(corr_val):
                        correlations.append((col1, col2, corr_val))
            
            # Sort by absolute correlation strength
            correlations.sort(key=lambda x: abs(x[2]), reverse=True)
            
            for col1, col2, corr_val in correlations:
                if corr_val > 0.8:
                    insights['strong_positive'].append((col1, col2, corr_val))
                elif corr_val < -0.8:
                    insights['strong_negative'].append((col1, col2, corr_val))
                elif 0.3 <= abs(corr_val) <= 0.7:
                    insights['interesting_pairs'].append((col1, col2, corr_val))
                elif abs(corr_val) < 0.1:
                    insights['weak_correlations'].append((col1, col2, corr_val))
        
        except Exception:
            pass
    
    return insights


def generate_enhanced_insights(df: pd.DataFrame, profiles: Dict[str, Dict]) -> List[str]:
    insights = []
    
    # Dataset size insights
    if len(df) > 100000:
        insights.append(f"📊 Large dataset with {len(df):,} rows - excellent for statistical analysis")
    elif len(df) < 100:
        insights.append(f"📊 Small dataset with {len(df)} rows - results may not be statistically significant")
    
    # Smart type distribution
    type_counts = {}
    for col, profile in profiles.items():
        smart_type = profile['smart_type']
        type_counts[smart_type] = type_counts.get(smart_type, 0) + 1
    
    if type_counts.get('identifier', 0) > 0:
        insights.append(f"🔑 {type_counts['identifier']} identifier column(s) detected - useful for joins")
    
    if type_counts.get('datetime', 0) > 0:
        insights.append(f"📅 {type_counts['datetime']} datetime column(s) - time series analysis possible")
    
    # Data quality insights
    high_quality_cols = [col for col, profile in profiles.items() if profile['quality_score'] > 90]
    low_quality_cols = [col for col, profile in profiles.items() if profile['quality_score'] < 70]
    
    if len(high_quality_cols) > len(df.columns) * 0.8:
        insights.append(f"✅ High data quality: {len(high_quality_cols)}/{len(df.columns)} columns have >90% quality score")
    elif len(low_quality_cols) > len(df.columns) * 0.3:
        insights.append(f"⚠️ Data quality concerns: {len(low_quality_cols)} columns have <70% quality score")
    
    # Missing data patterns
    missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100)
    if missing_pct > 20:
        insights.append(f"🚨 High missing data rate ({missing_pct:.1f}%) - data cleaning recommended")
    elif missing_pct > 5:
        insights.append(f"⚠️ Moderate missing data ({missing_pct:.1f}%) - check data quality")
    elif missing_pct == 0:
        insights.append(f"🎯 Perfect completeness: no missing values detected")
    
    # Correlation insights for numeric columns
    numeric_cols = [col for col, profile in profiles.items() if profile['smart_type'] == 'numeric']
    if len(numeric_cols) > 1:
        try:
            corr_matrix = df[numeric_cols].corr()
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if abs(corr_matrix.iloc[i, j]) > 0.8:
                        high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
            if high_corr_pairs:
                insights.append(f"🔗 Strong correlations found: {len(high_corr_pairs)} pairs with |r| > 0.8")
        except Exception:
            pass
    
    # Skewness insights
    skewed_cols = []
    for col, profile in profiles.items():
        if profile['smart_type'] == 'numeric' and abs(profile.get('skewness', 0)) > 2:
            skewed_cols.append(col)
    if skewed_cols:
        insights.append(f"📈 Highly skewed distributions detected in: {', '.join(skewed_cols[:3])}")
    
    return insights


def create_statistical_summary_cards(df: pd.DataFrame, profiles: Dict[str, Dict]) -> None:
    st.markdown("### Statistical Summary Cards")
    
    # Group columns by smart type
    type_groups = {}
    for col, profile in profiles.items():
        smart_type = profile['smart_type']
        if smart_type not in type_groups:
            type_groups[smart_type] = []
        type_groups[smart_type].append(col)
    
    # Create tabs for each data type
    type_tabs = st.tabs([t.replace('_', ' ').title() for t in type_groups.keys()])
    
    for i, (data_type, columns) in enumerate(type_groups.items()):
        with type_tabs[i]:
            if data_type == 'numeric':
                render_numeric_summary_cards(df, columns, profiles)
            elif data_type in ['categorical', 'high_cardinality']:
                render_categorical_summary_cards(df, columns, profiles)
            elif data_type == 'datetime':
                render_datetime_summary_cards(df, columns, profiles)
            elif data_type in ['text', 'identifier']:
                render_text_summary_cards(df, columns, profiles)
            elif data_type == 'numeric_categorical':
                render_categorical_summary_cards(df, columns, profiles)  # Treat as categorical


def render_numeric_summary_cards(df: pd.DataFrame, columns: List[str], profiles: Dict[str, Dict]) -> None:
    for col in columns:
        profile = profiles[col]
        col_data = df[col].dropna()
        
        with st.expander(f"{col}", expanded=len(columns) <= 3):
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean", f"{profile['mean']:.2f}")
                st.metric("Min", f"{profile['min']:.2f}")
            
            with col2:
                st.metric("Median", f"{col_data.median():.2f}")
                st.metric("Max", f"{profile['max']:.2f}")
            
            with col3:
                st.metric("Std Dev", f"{profile['std']:.2f}")
                st.metric("Skewness", f"{profile['skewness']:.2f}")
            
            with col4:
                st.metric("Missing", f"{profile['missing_pct']:.1f}%")
                st.metric("Unique", f"{profile['unique_count']:,}")
            
            # Distribution visualizations
            viz_col1, viz_col2 = st.columns(2)
            
            with viz_col1:
                # Histogram with KDE
                fig = px.histogram(df.dropna(subset=[col]), x=col, nbins=30, 
                                 title=f"Distribution of {col}",
                                 marginal="box")
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)
            
            with viz_col2:
                # Box plot with outliers
                fig = px.box(df.dropna(subset=[col]), y=col, 
                           title=f"Box Plot of {col}")
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)
            
            # Statistical insights
            insights = []
            if abs(profile['skewness']) > 1:
                skew_type = "right" if profile['skewness'] > 0 else "left"
                insights.append(f"📈 {skew_type.title()}-skewed distribution (skewness: {profile['skewness']:.2f})")
            
            if profile['std'] > profile['mean']:
                insights.append(f"📊 High variability (CV: {(profile['std']/profile['mean'])*100:.1f}%)")
            
            if insights:
                st.markdown("**Insights:**")
                for insight in insights:
                    st.info(insight)


def render_categorical_summary_cards(df: pd.DataFrame, columns: List[str], profiles: Dict[str, Dict]) -> None:
    for col in columns:
        profile = profiles[col]
        value_counts = df[col].value_counts()
        
        with st.expander(f"{col}", expanded=len(columns) <= 3):
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Unique Values", f"{profile['unique_count']:,}")
            
            with col2:
                st.metric("Most Frequent", str(profile['most_frequent'])[:20])
            
            with col3:
                st.metric("Mode Frequency", f"{profile['most_frequent_count']:,}")
            
            with col4:
                st.metric("Missing", f"{profile['missing_pct']:.1f}%")
            
            # Value distribution
            if len(value_counts) <= 20:  # Show bar chart for manageable categories
                fig = px.bar(x=value_counts.head(10).values, y=value_counts.head(10).index,
                           orientation='h', title=f"Top 10 Values in {col}")
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            # Value frequency table
            if len(value_counts) > 0:
                st.markdown("**Value Frequency:**")
                freq_df = pd.DataFrame({
                    'Value': value_counts.head(10).index,
                    'Count': value_counts.head(10).values,
                    'Percentage': (value_counts.head(10).values / len(df) * 100).round(2)
                })
                st.dataframe(freq_df, use_container_width=True)
            
            # Insights
            insights = []
            if profile['unique_count'] == 1:
                insights.append("⚠️ Single unique value - consider removing this column")
            elif profile['unique_count'] > len(df) * 0.9:
                insights.append("🔤 Very high cardinality - might be an identifier")
            elif profile['most_frequent_count'] / len(df) > 0.9:
                insights.append("📊 Single value dominates >90% of data")
            
            if insights:
                st.markdown("**Insights:**")
                for insight in insights:
                    st.warning(insight)


def render_datetime_summary_cards(df: pd.DataFrame, columns: List[str], profiles: Dict[str, Dict]) -> None:
    for col in columns:
        profile = profiles[col]
        col_data = df[col].dropna()
        
        with st.expander(f"{col}", expanded=len(columns) <= 3):
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Start Date", str(profile['min_date'])[:10])
            
            with col2:
                st.metric("End Date", str(profile['max_date'])[:10])
            
            with col3:
                st.metric("Date Range", profile['date_range'])
            
            with col4:
                st.metric("Missing", f"{profile['missing_pct']:.1f}%")
            
            # Time series visualization
            if len(col_data) > 1:
                # Create time series count
                time_counts = col_data.dt.date.value_counts().sort_index()
                fig = px.line(x=time_counts.index, y=time_counts.values,
                            title=f"Time Series Distribution of {col}")
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)


def render_text_summary_cards(df: pd.DataFrame, columns: List[str], profiles: Dict[str, Dict]) -> None:
    for col in columns:
        profile = profiles[col]
        
        with st.expander(f"{col}", expanded=len(columns) <= 3):
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Unique Values", f"{profile['unique_count']:,}")
            
            with col2:
                if 'avg_text_length' in profile:
                    st.metric("Avg Length", f"{profile['avg_text_length']:.0f} chars")
                else:
                    st.metric("Most Frequent", str(profile['most_frequent'])[:15])
            
            with col3:
                if 'max_text_length' in profile:
                    st.metric("Max Length", f"{profile['max_text_length']:.0f} chars")
                else:
                    st.metric("Mode Count", f"{profile['most_frequent_count']:,}")
            
            with col4:
                st.metric("Missing", f"{profile['missing_pct']:.1f}%")
            
            # Text analysis for long text fields
            if profile['smart_type'] == 'text':
                text_lengths = df[col].dropna().astype(str).str.len()
                fig = px.histogram(x=text_lengths, nbins=20, title=f"Text Length Distribution - {col}")
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)


def render_automated_insights(df: pd.DataFrame, profiles: Dict[str, Dict]) -> None:
    st.subheader("Automated Insights Engine")
    
    # Anomaly detection
    anomalies = detect_anomalies(df, profiles)
    correlation_insights = get_correlation_insights(df, profiles)
    
    # Anomaly summary
    st.markdown("### Anomaly Detection")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Outliers Found", len(anomalies['outliers']))
        if anomalies['outliers']:
            with st.expander("View Outlier Details"):
                for outlier in anomalies['outliers']:
                    st.write(f"**{outlier['column']}**: {outlier['count']} outliers ({outlier['percentage']:.1f}%)")
    
    with col2:
        st.metric("Pattern Anomalies", len(anomalies['patterns']))
        if anomalies['patterns']:
            with st.expander("View Pattern Details"):
                for pattern in anomalies['patterns']:
                    severity_emoji = "🔴" if pattern['severity'] == 'high' else "🟡"
                    st.write(f"{severity_emoji} **{pattern['type']}** in `{pattern['column']}`: {pattern['value']}")
    
    with col3:
        total_anomalies = len(anomalies['outliers']) + len(anomalies['patterns'])
        anomaly_score = max(0, 100 - (total_anomalies / len(df.columns)) * 10)
        st.metric("Anomaly Score", f"{anomaly_score:.0f}/100")
    
    # Correlation insights
    st.markdown("### Correlation Intelligence")
    
    if correlation_insights['strong_positive'] or correlation_insights['strong_negative']:
        st.markdown("**Strong Correlations Found:**")
        
        # Strong positive correlations
        if correlation_insights['strong_positive']:
            st.markdown("*Positive Correlations (r > 0.8):*")
            for col1, col2, corr in correlation_insights['strong_positive'][:5]:
                st.success(f"📈 **{col1}** ↔ **{col2}**: r = {corr:.3f}")
        
        # Strong negative correlations
        if correlation_insights['strong_negative']:
            st.markdown("*Negative Correlations (r < -0.8):*")
            for col1, col2, corr in correlation_insights['strong_negative'][:5]:
                st.error(f"📉 **{col1}** ↔ **{col2}**: r = {corr:.3f}")
    
    # Interesting moderate correlations
    if correlation_insights['interesting_pairs']:
        with st.expander("🔍 Interesting Moderate Correlations"):
            for col1, col2, corr in correlation_insights['interesting_pairs'][:10]:
                st.write(f"**{col1}** ↔ **{col2}**: r = {corr:.3f}")
    
    # Correlation heatmap for top correlations
    numeric_cols = [col for col, profile in profiles.items() if profile['smart_type'] == 'numeric']
    if len(numeric_cols) > 1:
        st.markdown("### Correlation Heatmap")
        try:
            corr_matrix = df[numeric_cols].corr()
            fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", 
                           title="Correlation Matrix", color_continuous_scale="RdBu",
                           zmin=-1, zmax=1)
            fig.update_layout(height=min(600, len(numeric_cols) * 40))
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.error("Could not generate correlation heatmap")


def render_simplified_overview(df: pd.DataFrame) -> None:
    st.subheader("Dataset Overview")
    
    # Generate smart profiles for type detection
    with st.spinner("Analyzing dataset..."):
        profiles = smart_column_profiling(df)
    
    # Basic metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Rows", f"{len(df):,}")
    with col2:
        st.metric("Columns", len(df.columns))
    with col3:
        missing_count = df.isnull().sum().sum()
        st.metric("Missing Values", f"{missing_count:,}")
    with col4:
        st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
    
    # Column types breakdown
    st.markdown("### Column Types")
    
    type_counts = {}
    type_examples = {}
    
    for col, profile in profiles.items():
        smart_type = profile['smart_type']
        if smart_type not in type_counts:
            type_counts[smart_type] = 0
            type_examples[smart_type] = []
        type_counts[smart_type] += 1
        if len(type_examples[smart_type]) < 3:  # Show max 3 examples
            type_examples[smart_type].append(col)
    
    # Display type breakdown with examples
    type_data = []
    for type_name, count in type_counts.items():
        examples = ", ".join(type_examples[type_name])
        if len(type_examples[type_name]) < count:
            examples += f" (+{count - len(type_examples[type_name])} more)"
        
        type_data.append({
            "Data Type": type_name.replace('_', ' ').title(),
            "Count": count,
            "Examples": examples
        })
    
    type_df = pd.DataFrame(type_data)
    st.dataframe(type_df, use_container_width=True, hide_index=True)
    
    # Simple data quality indicators
    if missing_count > 0 or df.duplicated().sum() > 0:
        st.markdown("### Data Quality Notes")
        
        quality_notes = []
        if missing_count > 0:
            missing_pct = (missing_count / (len(df) * len(df.columns))) * 100
            quality_notes.append(f"**Missing Data**: {missing_count:,} missing values ({missing_pct:.1f}% of total)")
        
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            quality_notes.append(f"**Duplicates**: {duplicate_count:,} duplicate rows ({duplicate_count/len(df)*100:.1f}%)")
        
        for note in quality_notes:
            st.info(note)
    
    # Column details in expandable section
    with st.expander("Detailed Column Information"):
        column_data = []
        for col, profile in profiles.items():
            column_data.append({
                "Column": col,
                "Type": profile['smart_type'].replace('_', ' ').title(),
                "Missing": f"{profile['missing_count']:,} ({profile['missing_pct']:.1f}%)",
                "Unique": f"{profile['unique_count']:,}",
                "Pandas Type": profile['pandas_type']
            })
        
        column_df = pd.DataFrame(column_data)
        st.dataframe(column_df, use_container_width=True)
    
    # Data preview
    st.markdown("### Data Preview")
    st.dataframe(df.head(10), use_container_width=True)


def render_interactive_statistical_dashboard(df: pd.DataFrame) -> None:
    st.subheader("Interactive Statistical Dashboard")
    
    # Generate profiles for statistical analysis
    with st.spinner("Generating statistical profiles..."):
        profiles = smart_column_profiling(df)
    
    # Statistical summary cards
    create_statistical_summary_cards(df, profiles)
    
    # Distribution comparison tool
    st.markdown("### Distribution Comparison Tool")
    
    numeric_cols = [col for col, profile in profiles.items() if profile['smart_type'] == 'numeric']
    
    if len(numeric_cols) >= 2:
        col1, col2 = st.columns(2)
        
        with col1:
            var1 = st.selectbox("Select first variable:", numeric_cols, key="dist_comp_1")
        
        with col2:
            var2 = st.selectbox("Select second variable:", [col for col in numeric_cols if col != var1], key="dist_comp_2")
        
        if var1 and var2:
            # Side-by-side distributions
            fig_col1, fig_col2 = st.columns(2)
            
            with fig_col1:
                fig = px.histogram(df, x=var1, nbins=30, title=f"Distribution of {var1}")
                st.plotly_chart(fig, use_container_width=True)
            
            with fig_col2:
                fig = px.histogram(df, x=var2, nbins=30, title=f"Distribution of {var2}")
                st.plotly_chart(fig, use_container_width=True)
            
            # Scatter plot comparison
            fig = px.scatter(df, x=var1, y=var2, title=f"{var1} vs {var2}",
                           trendline="ols", marginal_x="histogram", marginal_y="histogram")
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Statistical comparison
            col1, col2, col3 = st.columns(3)
            
            with col1:
                corr = df[var1].corr(df[var2])
                st.metric("Correlation", f"{corr:.3f}")
            
            with col2:
                ratio = df[var1].std() / df[var2].std() if df[var2].std() != 0 else float('inf')
                st.metric("Std Ratio", f"{ratio:.2f}")
            
            with col3:
                mean_diff = abs(df[var1].mean() - df[var2].mean())
                st.metric("Mean Difference", f"{mean_diff:.2f}")
    
    else:
        st.info("Need at least 2 numeric columns for distribution comparison.")


