"""Streamlit demo for AI Ethics Evaluation Framework."""

import json
import logging
from pathlib import Path
from typing import Dict, Any

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.framework import AIEthicsEvaluationFramework
from src.viz.plots import EthicsVisualizer


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI Ethics Evaluation Framework",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">AI Ethics Evaluation Framework</h1>', 
            unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ Important Disclaimer</h4>
    <p><strong>This framework is for research and educational purposes only.</strong></p>
    <ul>
        <li>XAI outputs may be unstable or misleading</li>
        <li>Not a substitute for human judgment</li>
        <li>Do not use for regulated decisions without human review</li>
        <li>Results should be interpreted with caution</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.title("Configuration")

# Configuration options
st.sidebar.subheader("Dataset Parameters")
n_samples = st.sidebar.slider("Number of Samples", 100, 2000, 1000)
n_features = st.sidebar.slider("Number of Features", 5, 20, 10)
n_classes = st.sidebar.selectbox("Number of Classes", [2, 3, 4], index=0)

st.sidebar.subheader("Model Parameters")
model_type = st.sidebar.selectbox("Model Type", ["random_forest", "logistic_regression"])
if model_type == "random_forest":
    n_estimators = st.sidebar.slider("Number of Estimators", 50, 200, 100)
    max_depth = st.sidebar.slider("Max Depth", 5, 20, 10)
else:
    n_estimators = None
    max_depth = None

st.sidebar.subheader("Evaluation Options")
include_shap = st.sidebar.checkbox("Include SHAP Explanations", value=True)
include_lime = st.sidebar.checkbox("Include LIME Explanations", value=True)
include_permutation = st.sidebar.checkbox("Include Permutation Importance", value=True)

# Main content
if st.button("Run AI Ethics Evaluation", type="primary"):
    
    with st.spinner("Running AI Ethics Evaluation..."):
        try:
            # Create temporary config
            config = {
                "random_seed": 42,
                "numpy_seed": 42,
                "torch_seed": 42,
                "device": "auto",
                "data": {
                    "name": "synthetic_ethics_dataset",
                    "n_samples": n_samples,
                    "n_features": n_features,
                    "n_classes": n_classes,
                    "test_size": 0.2,
                    "val_size": 0.2,
                    "sensitive_attributes": ["gender", "race", "age_group"]
                },
                "model": {
                    "name": model_type,
                    "params": {
                        "random_state": 42,
                        "n_estimators": n_estimators if n_estimators else 100,
                        "max_depth": max_depth if max_depth else 10
                    }
                },
                "evaluation": {
                    "metrics": ["accuracy", "precision", "recall", "f1", "auc"],
                    "fairness_metrics": ["demographic_parity", "equalized_odds", "equal_opportunity", "calibration_parity"],
                    "explainability_methods": []
                },
                "visualization": {
                    "figsize": [12, 8],
                    "dpi": 100,
                    "style": "seaborn-v0_8"
                },
                "logging": {
                    "level": "INFO",
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                }
            }
            
            # Add explainability methods based on checkboxes
            explainability_methods = []
            if include_shap:
                explainability_methods.append("shap")
            if include_lime:
                explainability_methods.append("lime")
            if include_permutation:
                explainability_methods.append("permutation_importance")
            
            config["evaluation"]["explainability_methods"] = explainability_methods
            
            # Save temporary config
            config_path = "temp_config.yaml"
            import yaml
            with open(config_path, "w") as f:
                yaml.dump(config, f)
            
            # Initialize and run framework
            framework = AIEthicsEvaluationFramework(config_path)
            results = framework.run_complete_evaluation()
            
            # Clean up temporary config
            Path(config_path).unlink()
            
            st.success("Evaluation completed successfully!")
            
            # Display results
            st.header("📊 Evaluation Results")
            
            # Performance Metrics
            st.subheader("Model Performance")
            performance = results["performance"]
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{performance['accuracy']:.3f}")
            with col2:
                st.metric("Precision", f"{performance['precision']:.3f}")
            with col3:
                st.metric("Recall", f"{performance['recall']:.3f}")
            with col4:
                st.metric("F1 Score", f"{performance['f1']:.3f}")
            
            if "auc" in performance:
                st.metric("AUC", f"{performance['auc']:.3f}")
            
            # Fairness Metrics
            st.subheader("Fairness Evaluation")
            fairness_summary = results["fairness"]["summary"]
            
            # Create fairness metrics DataFrame
            fairness_data = []
            for key, value in fairness_summary.items():
                if isinstance(value, (int, float)):
                    parts = key.split("_")
                    if len(parts) >= 3:
                        attribute = parts[0]
                        metric = "_".join(parts[1:-1])
                        metric_type = parts[-1]
                        fairness_data.append({
                            "Attribute": attribute,
                            "Metric": metric.replace("_", " ").title(),
                            "Type": metric_type.title(),
                            "Value": value
                        })
            
            if fairness_data:
                fairness_df = pd.DataFrame(fairness_data)
                
                # Group by metric type
                for metric_type in fairness_df["Type"].unique():
                    st.write(f"**{metric_type}:**")
                    metric_df = fairness_df[fairness_df["Type"] == metric_type]
                    
                    # Create bar chart
                    fig = px.bar(
                        metric_df,
                        x="Attribute",
                        y="Value",
                        color="Metric",
                        title=f"{metric_type} by Attribute",
                        barmode="group"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Explainability Results
            st.subheader("Explainability Analysis")
            explainability = results["explainability"]
            
            if "explanations" in explainability:
                explanations = explainability["explanations"]
                
                # Feature Importance Comparison
                if "comparison" in explainability and "rankings" in explainability["comparison"]:
                    rankings = explainability["comparison"]["rankings"]
                    
                    # Create comparison DataFrame
                    comparison_data = []
                    for method, ranking in rankings.items():
                        for i, feature_idx in enumerate(ranking):
                            comparison_data.append({
                                "Method": method.replace("_", " ").title(),
                                "Rank": i + 1,
                                "Feature": f"Feature_{feature_idx}"
                            })
                    
                    comparison_df = pd.DataFrame(comparison_data)
                    
                    # Create heatmap
                    pivot_df = comparison_df.pivot(index="Feature", columns="Method", values="Rank")
                    fig = px.imshow(
                        pivot_df,
                        title="Feature Importance Rankings Comparison",
                        color_continuous_scale="RdYlBu_r"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Individual method results
                for method, exp_data in explanations.items():
                    if "error" not in exp_data:
                        st.write(f"**{method.upper()} Results:**")
                        
                        if method == "shap" and "global_importance" in exp_data:
                            importance = exp_data["global_importance"]
                            feature_names = exp_data["feature_names"]
                            
                            # Create feature importance plot
                            importance_df = pd.DataFrame({
                                "Feature": feature_names,
                                "Importance": importance
                            }).sort_values("Importance", ascending=True)
                            
                            fig = px.bar(
                                importance_df.tail(10),
                                x="Importance",
                                y="Feature",
                                orientation="h",
                                title=f"Top 10 Feature Importance ({method.upper()})"
                            )
                            st.plotly_chart(fig, use_container_width=True)
            
            # Summary Statistics
            st.subheader("Summary Statistics")
            summary = framework.get_summary_report()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Dataset Information:**")
                dataset_info = summary["dataset_info"]
                st.write(f"- Samples: {dataset_info['n_samples']}")
                st.write(f"- Features: {dataset_info['n_features']}")
                st.write(f"- Classes: {dataset_info['n_classes']}")
                st.write(f"- Sensitive Attributes: {', '.join(dataset_info['sensitive_attributes'])}")
            
            with col2:
                st.write("**Model Information:**")
                model_info = summary["model_info"]
                st.write(f"- Type: {model_info['type']}")
                st.write(f"- Parameters: {model_info['parameters']}")
            
            # Download results
            st.subheader("Download Results")
            results_json = json.dumps(results, indent=2, default=str)
            st.download_button(
                label="Download Results (JSON)",
                data=results_json,
                file_name="ethics_evaluation_results.json",
                mime="application/json"
            )
            
        except Exception as e:
            st.error(f"Error during evaluation: {str(e)}")
            logger.error(f"Error in Streamlit demo: {e}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    <p>AI Ethics Evaluation Framework - Research and Educational Use Only</p>
    <p>⚠️ This tool is not intended for production use without proper validation</p>
</div>
""", unsafe_allow_html=True)
