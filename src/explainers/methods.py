"""Explainability methods for AI Ethics Evaluation Framework."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import shap
import lime
import lime.tabular
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


logger = logging.getLogger(__name__)


class ExplainabilityEvaluator:
    """Comprehensive explainability evaluation for machine learning models."""
    
    def __init__(self, model: Any, feature_names: List[str]):
        """Initialize explainability evaluator.
        
        Args:
            model: Trained machine learning model
            feature_names: List of feature names
        """
        self.model = model
        self.feature_names = feature_names
        self.explainers = {}
    
    def get_shap_explanations(
        self,
        X: np.ndarray,
        X_background: Optional[np.ndarray] = None,
        max_samples: int = 100,
    ) -> Dict[str, Any]:
        """Get SHAP explanations for model predictions.
        
        Args:
            X: Input data to explain
            X_background: Background data for SHAP (optional)
            max_samples: Maximum number of samples to use
            
        Returns:
            Dictionary containing SHAP explanations
        """
        try:
            # Limit samples for computational efficiency
            if len(X) > max_samples:
                indices = np.random.choice(len(X), max_samples, replace=False)
                X_sample = X[indices]
            else:
                X_sample = X
                indices = np.arange(len(X))
            
            # Create SHAP explainer
            if X_background is not None:
                explainer = shap.Explainer(self.model, X_background)
            else:
                explainer = shap.Explainer(self.model)
            
            # Calculate SHAP values
            shap_values = explainer(X_sample)
            
            # Calculate global feature importance
            global_importance = np.abs(shap_values.values).mean(axis=0)
            
            return {
                "shap_values": shap_values,
                "global_importance": global_importance,
                "feature_names": self.feature_names,
                "sample_indices": indices,
            }
            
        except Exception as e:
            logger.error(f"Error calculating SHAP explanations: {e}")
            return {"error": str(e)}
    
    def get_lime_explanations(
        self,
        X: np.ndarray,
        X_train: np.ndarray,
        max_samples: int = 10,
        num_features: int = 5,
    ) -> Dict[str, Any]:
        """Get LIME explanations for model predictions.
        
        Args:
            X: Input data to explain
            X_train: Training data for LIME
            max_samples: Maximum number of samples to explain
            num_features: Number of features to include in explanations
            
        Returns:
            Dictionary containing LIME explanations
        """
        try:
            # Limit samples for computational efficiency
            if len(X) > max_samples:
                indices = np.random.choice(len(X), max_samples, replace=False)
                X_sample = X[indices]
            else:
                X_sample = X
                indices = np.arange(len(X))
            
            # Create LIME explainer
            explainer = lime.tabular.LimeTabularExplainer(
                X_train,
                feature_names=self.feature_names,
                mode="classification",
                random_state=42,
            )
            
            # Get explanations for each sample
            explanations = []
            for i, sample in enumerate(X_sample):
                exp = explainer.explain_instance(
                    sample,
                    self.model.predict_proba,
                    num_features=num_features,
                )
                explanations.append(exp)
            
            return {
                "explanations": explanations,
                "sample_indices": indices,
                "feature_names": self.feature_names,
            }
            
        except Exception as e:
            logger.error(f"Error calculating LIME explanations: {e}")
            return {"error": str(e)}
    
    def get_permutation_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_repeats: int = 10,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Get permutation importance for model features.
        
        Args:
            X: Input data
            y: Target labels
            n_repeats: Number of permutation repeats
            random_state: Random seed
            
        Returns:
            Dictionary containing permutation importance
        """
        try:
            # Calculate permutation importance
            perm_importance = permutation_importance(
                self.model,
                X,
                y,
                n_repeats=n_repeats,
                random_state=random_state,
                scoring="accuracy",
            )
            
            return {
                "importances": perm_importance.importances_mean,
                "importances_std": perm_importance.importances_std,
                "feature_names": self.feature_names,
            }
            
        except Exception as e:
            logger.error(f"Error calculating permutation importance: {e}")
            return {"error": str(e)}
    
    def get_partial_dependence(
        self,
        X: np.ndarray,
        features: Optional[List[int]] = None,
        grid_resolution: int = 20,
    ) -> Dict[str, Any]:
        """Get partial dependence plots for model features.
        
        Args:
            X: Input data
            features: List of feature indices to analyze
            grid_resolution: Resolution of the grid
            
        Returns:
            Dictionary containing partial dependence data
        """
        try:
            if features is None:
                features = list(range(min(5, len(self.feature_names))))  # Limit to 5 features
            
            pdp_results = {}
            for feature_idx in features:
                if feature_idx < len(self.feature_names):
                    feature_name = self.feature_names[feature_idx]
                    
                    # Calculate partial dependence
                    pdp_result = partial_dependence(
                        self.model,
                        X,
                        [feature_idx],
                        grid_resolution=grid_resolution,
                    )
                    
                    pdp_results[feature_name] = {
                        "values": pdp_result["values"][0],
                        "grid": pdp_result["grid"][0],
                        "feature_idx": feature_idx,
                    }
            
            return pdp_results
            
        except Exception as e:
            logger.error(f"Error calculating partial dependence: {e}")
            return {"error": str(e)}
    
    def get_feature_importance(self) -> Dict[str, Any]:
        """Get feature importance from model if available.
        
        Returns:
            Dictionary containing feature importance
        """
        try:
            if hasattr(self.model, "feature_importances_"):
                return {
                    "importances": self.model.feature_importances_,
                    "feature_names": self.feature_names,
                }
            elif hasattr(self.model, "coef_"):
                # For linear models, use absolute coefficients
                return {
                    "importances": np.abs(self.model.coef_[0]),
                    "feature_names": self.feature_names,
                }
            else:
                logger.warning("Model does not have feature importance attribute")
                return {"error": "Model does not support feature importance"}
                
        except Exception as e:
            logger.error(f"Error getting feature importance: {e}")
            return {"error": str(e)}
    
    def get_comprehensive_explanations(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_train: np.ndarray,
        methods: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Get comprehensive explanations using multiple methods.
        
        Args:
            X: Input data to explain
            y: Target labels
            X_train: Training data
            methods: List of explanation methods to use
            
        Returns:
            Dictionary containing comprehensive explanations
        """
        if methods is None:
            methods = ["shap", "lime", "permutation_importance", "partial_dependence"]
        
        explanations = {}
        
        for method in methods:
            logger.info(f"Calculating {method} explanations")
            
            if method == "shap":
                explanations["shap"] = self.get_shap_explanations(X)
            elif method == "lime":
                explanations["lime"] = self.get_lime_explanations(X, X_train)
            elif method == "permutation_importance":
                explanations["permutation_importance"] = self.get_permutation_importance(X, y)
            elif method == "partial_dependence":
                explanations["partial_dependence"] = self.get_partial_dependence(X)
            elif method == "feature_importance":
                explanations["feature_importance"] = self.get_feature_importance()
        
        return explanations
    
    def compare_explanations(
        self,
        explanations: Dict[str, Any],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Compare explanations across different methods.
        
        Args:
            explanations: Dictionary of explanations from different methods
            top_k: Number of top features to compare
            
        Returns:
            Dictionary containing comparison results
        """
        comparison = {}
        
        # Extract feature importance rankings
        rankings = {}
        
        for method, exp_data in explanations.items():
            if "error" in exp_data:
                continue
                
            if method == "shap" and "global_importance" in exp_data:
                importances = exp_data["global_importance"]
                rankings[method] = np.argsort(importances)[::-1][:top_k]
            elif method == "permutation_importance" and "importances" in exp_data:
                importances = exp_data["importances"]
                rankings[method] = np.argsort(importances)[::-1][:top_k]
            elif method == "feature_importance" and "importances" in exp_data:
                importances = exp_data["importances"]
                rankings[method] = np.argsort(importances)[::-1][:top_k]
        
        # Calculate agreement between methods
        if len(rankings) > 1:
            methods = list(rankings.keys())
            agreement_matrix = np.zeros((len(methods), len(methods)))
            
            for i, method1 in enumerate(methods):
                for j, method2 in enumerate(methods):
                    if i != j:
                        # Calculate Jaccard similarity
                        set1 = set(rankings[method1])
                        set2 = set(rankings[method2])
                        intersection = len(set1.intersection(set2))
                        union = len(set1.union(set2))
                        agreement_matrix[i, j] = intersection / union if union > 0 else 0
            
            comparison["rankings"] = rankings
            comparison["agreement_matrix"] = agreement_matrix
            comparison["method_names"] = methods
        
        return comparison
