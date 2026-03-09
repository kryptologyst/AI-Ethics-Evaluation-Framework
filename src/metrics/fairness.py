"""Fairness evaluation metrics and methods for AI Ethics Evaluation Framework."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.calibration import calibration_curve


logger = logging.getLogger(__name__)


class FairnessEvaluator:
    """Comprehensive fairness evaluation for machine learning models."""
    
    def __init__(self, sensitive_attributes: List[str]):
        """Initialize fairness evaluator.
        
        Args:
            sensitive_attributes: List of sensitive attribute names
        """
        self.sensitive_attributes = sensitive_attributes
    
    def calculate_demographic_parity(
        self,
        y_pred: np.ndarray,
        sensitive_attr: np.ndarray,
        positive_label: int = 1,
    ) -> Dict[str, float]:
        """Calculate demographic parity metrics.
        
        Args:
            y_pred: Model predictions
            sensitive_attr: Sensitive attribute values
            positive_label: Positive class label
            
        Returns:
            Dictionary of demographic parity metrics
        """
        unique_groups = np.unique(sensitive_attr)
        group_rates = {}
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            group_rate = np.mean(y_pred[group_mask] == positive_label)
            group_rates[f"group_{group}"] = group_rate
        
        # Calculate demographic parity difference
        rates = list(group_rates.values())
        dp_difference = max(rates) - min(rates)
        
        # Calculate demographic parity ratio
        dp_ratio = min(rates) / max(rates) if max(rates) > 0 else 0
        
        return {
            "demographic_parity_difference": dp_difference,
            "demographic_parity_ratio": dp_ratio,
            "group_rates": group_rates,
        }
    
    def calculate_equalized_odds(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_attr: np.ndarray,
        positive_label: int = 1,
    ) -> Dict[str, float]:
        """Calculate equalized odds metrics.
        
        Args:
            y_true: True labels
            y_pred: Model predictions
            sensitive_attr: Sensitive attribute values
            positive_label: Positive class label
            
        Returns:
            Dictionary of equalized odds metrics
        """
        unique_groups = np.unique(sensitive_attr)
        group_metrics = {}
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            y_true_group = y_true[group_mask]
            y_pred_group = y_pred[group_mask]
            
            # Calculate TPR and FPR
            tn, fp, fn, tp = confusion_matrix(y_true_group, y_pred_group).ravel()
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            group_metrics[f"group_{group}"] = {"tpr": tpr, "fpr": fpr}
        
        # Calculate equalized odds differences
        tprs = [metrics["tpr"] for metrics in group_metrics.values()]
        fprs = [metrics["fpr"] for metrics in group_metrics.values()]
        
        eo_tpr_diff = max(tprs) - min(tprs)
        eo_fpr_diff = max(fprs) - min(fprs)
        
        return {
            "equalized_odds_tpr_difference": eo_tpr_diff,
            "equalized_odds_fpr_difference": eo_fpr_diff,
            "group_metrics": group_metrics,
        }
    
    def calculate_equal_opportunity(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_attr: np.ndarray,
        positive_label: int = 1,
    ) -> Dict[str, float]:
        """Calculate equal opportunity metrics.
        
        Args:
            y_true: True labels
            y_pred: Model predictions
            sensitive_attr: Sensitive attribute values
            positive_label: Positive class label
            
        Returns:
            Dictionary of equal opportunity metrics
        """
        unique_groups = np.unique(sensitive_attr)
        group_tprs = {}
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            y_true_group = y_true[group_mask]
            y_pred_group = y_pred[group_mask]
            
            # Calculate TPR for positive class only
            positive_mask = y_true_group == positive_label
            if np.sum(positive_mask) > 0:
                tpr = np.mean(y_pred_group[positive_mask] == positive_label)
            else:
                tpr = 0
            
            group_tprs[f"group_{group}"] = tpr
        
        # Calculate equal opportunity difference
        tprs = list(group_tprs.values())
        eo_difference = max(tprs) - min(tprs)
        
        return {
            "equal_opportunity_difference": eo_difference,
            "group_tprs": group_tprs,
        }
    
    def calculate_calibration_parity(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        sensitive_attr: np.ndarray,
        positive_label: int = 1,
        n_bins: int = 10,
    ) -> Dict[str, float]:
        """Calculate calibration parity metrics.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            sensitive_attr: Sensitive attribute values
            positive_label: Positive class label
            n_bins: Number of bins for calibration
            
        Returns:
            Dictionary of calibration parity metrics
        """
        unique_groups = np.unique(sensitive_attr)
        group_calibration = {}
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            y_true_group = y_true[group_mask]
            y_proba_group = y_proba[group_mask]
            
            if len(y_true_group) > 0:
                # Calculate calibration curve
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    y_true_group, y_proba_group, n_bins=n_bins
                )
                
                # Calculate calibration error
                calibration_error = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
                
                group_calibration[f"group_{group}"] = {
                    "calibration_error": calibration_error,
                    "fraction_of_positives": fraction_of_positives,
                    "mean_predicted_value": mean_predicted_value,
                }
        
        # Calculate calibration parity difference
        calibration_errors = [metrics["calibration_error"] for metrics in group_calibration.values()]
        cp_difference = max(calibration_errors) - min(calibration_errors)
        
        return {
            "calibration_parity_difference": cp_difference,
            "group_calibration": group_calibration,
        }
    
    def calculate_comprehensive_fairness(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray],
        sensitive_attributes: Dict[str, np.ndarray],
        positive_label: int = 1,
    ) -> Dict[str, Any]:
        """Calculate comprehensive fairness metrics.
        
        Args:
            y_true: True labels
            y_pred: Model predictions
            y_proba: Predicted probabilities (optional)
            sensitive_attributes: Dictionary mapping attribute names to values
            positive_label: Positive class label
            
        Returns:
            Dictionary of comprehensive fairness metrics
        """
        fairness_results = {}
        
        for attr_name, attr_values in sensitive_attributes.items():
            logger.info(f"Calculating fairness metrics for {attr_name}")
            
            # Demographic parity
            dp_metrics = self.calculate_demographic_parity(
                y_pred, attr_values, positive_label
            )
            
            # Equalized odds
            eo_metrics = self.calculate_equalized_odds(
                y_true, y_pred, attr_values, positive_label
            )
            
            # Equal opportunity
            eo_opp_metrics = self.calculate_equal_opportunity(
                y_true, y_pred, attr_values, positive_label
            )
            
            # Calibration parity (if probabilities available)
            cp_metrics = {}
            if y_proba is not None:
                cp_metrics = self.calculate_calibration_parity(
                    y_true, y_proba, attr_values, positive_label
                )
            
            fairness_results[attr_name] = {
                "demographic_parity": dp_metrics,
                "equalized_odds": eo_metrics,
                "equal_opportunity": eo_opp_metrics,
                "calibration_parity": cp_metrics,
            }
        
        return fairness_results
    
    def get_fairness_summary(self, fairness_results: Dict[str, Any]) -> Dict[str, float]:
        """Get summary of fairness metrics.
        
        Args:
            fairness_results: Comprehensive fairness results
            
        Returns:
            Dictionary of summary fairness metrics
        """
        summary = {}
        
        for attr_name, attr_results in fairness_results.items():
            # Demographic parity
            dp_diff = attr_results["demographic_parity"]["demographic_parity_difference"]
            dp_ratio = attr_results["demographic_parity"]["demographic_parity_ratio"]
            
            # Equalized odds
            eo_tpr_diff = attr_results["equalized_odds"]["equalized_odds_tpr_difference"]
            eo_fpr_diff = attr_results["equalized_odds"]["equalized_odds_fpr_difference"]
            
            # Equal opportunity
            eo_opp_diff = attr_results["equal_opportunity"]["equal_opportunity_difference"]
            
            # Calibration parity
            cp_diff = 0
            if attr_results["calibration_parity"]:
                cp_diff = attr_results["calibration_parity"]["calibration_parity_difference"]
            
            summary[f"{attr_name}_demographic_parity_difference"] = dp_diff
            summary[f"{attr_name}_demographic_parity_ratio"] = dp_ratio
            summary[f"{attr_name}_equalized_odds_tpr_difference"] = eo_tpr_diff
            summary[f"{attr_name}_equalized_odds_fpr_difference"] = eo_fpr_diff
            summary[f"{attr_name}_equal_opportunity_difference"] = eo_opp_diff
            summary[f"{attr_name}_calibration_parity_difference"] = cp_diff
        
        return summary
