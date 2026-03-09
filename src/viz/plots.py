"""Visualization utilities for AI Ethics Evaluation Framework."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap


logger = logging.getLogger(__name__)


class EthicsVisualizer:
    """Visualization utilities for AI ethics evaluation results."""
    
    def __init__(self, output_dir: str = "assets"):
        """Initialize visualizer.
        
        Args:
            output_dir: Directory to save visualization outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use("seaborn-v0_8")
        sns.set_palette("husl")
    
    def plot_fairness_metrics(
        self,
        fairness_results: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> None:
        """Plot fairness metrics.
        
        Args:
            fairness_results: Fairness evaluation results
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle("Fairness Metrics Overview", fontsize=16, fontweight="bold")
        
        # Extract metrics for plotting
        metrics_data = []
        for attr_name, attr_results in fairness_results["detailed"].items():
            # Demographic parity
            dp_diff = attr_results["demographic_parity"]["demographic_parity_difference"]
            dp_ratio = attr_results["demographic_parity"]["demographic_parity_ratio"]
            
            # Equalized odds
            eo_tpr_diff = attr_results["equalized_odds"]["equalized_odds_tpr_difference"]
            eo_fpr_diff = attr_results["equalized_odds"]["equalized_odds_fpr_difference"]
            
            # Equal opportunity
            eo_opp_diff = attr_results["equal_opportunity"]["equal_opportunity_difference"]
            
            metrics_data.append({
                "attribute": attr_name,
                "demographic_parity_difference": dp_diff,
                "demographic_parity_ratio": dp_ratio,
                "equalized_odds_tpr_difference": eo_tpr_diff,
                "equalized_odds_fpr_difference": eo_fpr_diff,
                "equal_opportunity_difference": eo_opp_diff,
            })
        
        df_metrics = pd.DataFrame(metrics_data)
        
        # Plot demographic parity difference
        axes[0, 0].bar(df_metrics["attribute"], df_metrics["demographic_parity_difference"])
        axes[0, 0].set_title("Demographic Parity Difference")
        axes[0, 0].set_ylabel("Difference")
        axes[0, 0].tick_params(axis="x", rotation=45)
        
        # Plot demographic parity ratio
        axes[0, 1].bar(df_metrics["attribute"], df_metrics["demographic_parity_ratio"])
        axes[0, 1].set_title("Demographic Parity Ratio")
        axes[0, 1].set_ylabel("Ratio")
        axes[0, 1].tick_params(axis="x", rotation=45)
        
        # Plot equalized odds differences
        x = np.arange(len(df_metrics["attribute"]))
        width = 0.35
        axes[1, 0].bar(x - width/2, df_metrics["equalized_odds_tpr_difference"], 
                       width, label="TPR Difference")
        axes[1, 0].bar(x + width/2, df_metrics["equalized_odds_fpr_difference"], 
                       width, label="FPR Difference")
        axes[1, 0].set_title("Equalized Odds Differences")
        axes[1, 0].set_ylabel("Difference")
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(df_metrics["attribute"], rotation=45)
        axes[1, 0].legend()
        
        # Plot equal opportunity difference
        axes[1, 1].bar(df_metrics["attribute"], df_metrics["equal_opportunity_difference"])
        axes[1, 1].set_title("Equal Opportunity Difference")
        axes[1, 1].set_ylabel("Difference")
        axes[1, 1].tick_params(axis="x", rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
    def plot_performance_metrics(
        self,
        performance_metrics: Dict[str, float],
        save_path: Optional[str] = None,
    ) -> None:
        """Plot performance metrics.
        
        Args:
            performance_metrics: Performance evaluation results
            save_path: Optional path to save the plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = list(performance_metrics.keys())
        values = list(performance_metrics.values())
        
        bars = ax.bar(metrics, values, color="skyblue", alpha=0.7)
        ax.set_title("Model Performance Metrics", fontsize=14, fontweight="bold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f"{value:.3f}", ha="center", va="bottom")
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
    def plot_feature_importance(
        self,
        explanations: Dict[str, Any],
        method: str = "shap",
        top_k: int = 10,
        save_path: Optional[str] = None,
    ) -> None:
        """Plot feature importance from explanations.
        
        Args:
            explanations: Explanation results
            method: Explanation method to use
            top_k: Number of top features to show
            save_path: Optional path to save the plot
        """
        if method not in explanations or "error" in explanations[method]:
            logger.warning(f"No valid {method} explanations available")
            return
        
        exp_data = explanations[method]
        
        if method == "shap" and "global_importance" in exp_data:
            importances = exp_data["global_importance"]
            feature_names = exp_data["feature_names"]
        elif method == "permutation_importance" and "importances" in exp_data:
            importances = exp_data["importances"]
            feature_names = exp_data["feature_names"]
        elif method == "feature_importance" and "importances" in exp_data:
            importances = exp_data["importances"]
            feature_names = exp_data["feature_names"]
        else:
            logger.warning(f"No valid importance data for {method}")
            return
        
        # Get top k features
        top_indices = np.argsort(importances)[::-1][:top_k]
        top_importances = importances[top_indices]
        top_features = [feature_names[i] for i in top_indices]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bars = ax.barh(range(len(top_features)), top_importances, color="lightcoral")
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.set_xlabel("Importance Score")
        ax.set_title(f"Top {top_k} Feature Importance ({method.upper()})", 
                    fontsize=14, fontweight="bold")
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, top_importances)):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                   f"{value:.3f}", ha="left", va="center")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
    def plot_explanation_comparison(
        self,
        comparison: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> None:
        """Plot comparison of explanation methods.
        
        Args:
            comparison: Explanation comparison results
            save_path: Optional path to save the plot
        """
        if "agreement_matrix" not in comparison:
            logger.warning("No agreement matrix available for comparison")
            return
        
        agreement_matrix = comparison["agreement_matrix"]
        method_names = comparison["method_names"]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        im = ax.imshow(agreement_matrix, cmap="Blues", vmin=0, vmax=1)
        
        # Add text annotations
        for i in range(len(method_names)):
            for j in range(len(method_names)):
                text = ax.text(j, i, f"{agreement_matrix[i, j]:.2f}",
                             ha="center", va="center", color="black")
        
        ax.set_xticks(range(len(method_names)))
        ax.set_yticks(range(len(method_names)))
        ax.set_xticklabels(method_names, rotation=45)
        ax.set_yticklabels(method_names)
        ax.set_title("Explanation Method Agreement Matrix", fontsize=14, fontweight="bold")
        
        # Add colorbar
        cbar = plt.colorbar(im)
        cbar.set_label("Jaccard Similarity", rotation=270, labelpad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
    def plot_shap_summary(
        self,
        explanations: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> None:
        """Plot SHAP summary plot.
        
        Args:
            explanations: Explanation results
            save_path: Optional path to save the plot
        """
        if "shap" not in explanations or "error" in explanations["shap"]:
            logger.warning("No valid SHAP explanations available")
            return
        
        shap_values = explanations["shap"]["shap_values"]
        
        # Create SHAP summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, show=False)
        plt.title("SHAP Summary Plot", fontsize=14, fontweight="bold")
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
    def create_comprehensive_report(
        self,
        results: Dict[str, Any],
        save_prefix: str = "ethics_evaluation",
    ) -> None:
        """Create comprehensive visualization report.
        
        Args:
            results: Complete evaluation results
            save_prefix: Prefix for saved files
        """
        logger.info("Creating comprehensive visualization report")
        
        # Plot performance metrics
        if "performance" in results:
            self.plot_performance_metrics(
                results["performance"],
                f"{save_prefix}_performance.png"
            )
        
        # Plot fairness metrics
        if "fairness" in results:
            self.plot_fairness_metrics(
                results["fairness"],
                f"{save_prefix}_fairness.png"
            )
        
        # Plot explainability results
        if "explainability" in results:
            explanations = results["explainability"]["explanations"]
            
            # Plot feature importance for different methods
            for method in ["shap", "permutation_importance", "feature_importance"]:
                if method in explanations:
                    self.plot_feature_importance(
                        explanations,
                        method,
                        save_path=f"{save_prefix}_importance_{method}.png"
                    )
            
            # Plot SHAP summary
            self.plot_shap_summary(
                explanations,
                f"{save_prefix}_shap_summary.png"
            )
            
            # Plot explanation comparison
            if "comparison" in results["explainability"]:
                self.plot_explanation_comparison(
                    results["explainability"]["comparison"],
                    f"{save_prefix}_explanation_comparison.png"
                )
        
        logger.info(f"Comprehensive report saved to {self.output_dir}")
    
    def plot_calibration_curves(
        self,
        fairness_results: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> None:
        """Plot calibration curves for different groups.
        
        Args:
            fairness_results: Fairness evaluation results
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(1, len(fairness_results["detailed"]), 
                                figsize=(5 * len(fairness_results["detailed"]), 5))
        if len(fairness_results["detailed"]) == 1:
            axes = [axes]
        
        for i, (attr_name, attr_results) in enumerate(fairness_results["detailed"].items()):
            if "calibration_parity" in attr_results and attr_results["calibration_parity"]:
                calibration_data = attr_results["calibration_parity"]["group_calibration"]
                
                for group_name, group_data in calibration_data.items():
                    fraction_of_positives = group_data["fraction_of_positives"]
                    mean_predicted_value = group_data["mean_predicted_value"]
                    
                    axes[i].plot(mean_predicted_value, fraction_of_positives, 
                               marker="o", label=group_name)
                
                axes[i].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
                axes[i].set_xlabel("Mean Predicted Probability")
                axes[i].set_ylabel("Fraction of Positives")
                axes[i].set_title(f"Calibration Curves - {attr_name}")
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches="tight")
        plt.show()
