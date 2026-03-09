"""Main AI Ethics Evaluation Framework."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from .data.generation import SyntheticEthicsDataset, DataPreprocessor, create_data_splits
from .metrics.fairness import FairnessEvaluator
from .explainers.methods import ExplainabilityEvaluator
from .utils.core import ConfigManager, set_seeds


logger = logging.getLogger(__name__)


class AIEthicsEvaluationFramework:
    """Main framework for AI Ethics Evaluation."""
    
    def __init__(self, config_path: str):
        """Initialize the framework.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.config
        
        # Initialize components
        self.data_generator = None
        self.preprocessor = None
        self.model = None
        self.fairness_evaluator = None
        self.explainability_evaluator = None
        
        # Data storage
        self.data = {}
        self.results = {}
        
        logger.info("AI Ethics Evaluation Framework initialized")
    
    def generate_data(self) -> None:
        """Generate synthetic dataset."""
        logger.info("Generating synthetic dataset")
        
        data_config = self.config.data
        self.data_generator = SyntheticEthicsDataset(
            n_samples=data_config.n_samples,
            n_features=data_config.n_features,
            n_classes=data_config.n_classes,
            sensitive_attributes=data_config.sensitive_attributes,
            random_state=self.config.random_seed,
        )
        
        # Generate data
        df, target, metadata = self.data_generator.generate_data()
        
        # Save data
        data_dir = Path("data/processed")
        self.data_generator.save_dataset(df, target, metadata, data_dir)
        
        # Store in memory
        self.data["features"] = df
        self.data["target"] = target
        self.data["metadata"] = metadata
        
        logger.info(f"Generated dataset with {len(df)} samples and {len(df.columns)} features")
    
    def preprocess_data(self) -> None:
        """Preprocess the dataset."""
        logger.info("Preprocessing data")
        
        if "features" not in self.data or "target" not in self.data:
            raise ValueError("Data must be generated before preprocessing")
        
        # Initialize preprocessor
        self.preprocessor = DataPreprocessor()
        
        # Get sensitive attributes
        sensitive_attributes = self.data["metadata"]["sensitive_attributes"]
        
        # Fit and transform data
        X_scaled, y_encoded = self.preprocessor.fit_transform(
            self.data["features"],
            self.data["target"],
            sensitive_attributes,
        )
        
        # Create data splits
        X_train, X_val, X_test, y_train, y_val, y_test = create_data_splits(
            X_scaled,
            y_encoded,
            test_size=self.config.data.test_size,
            val_size=self.config.data.val_size,
            random_state=self.config.random_seed,
        )
        
        # Store processed data
        self.data["X_train"] = X_train
        self.data["X_val"] = X_val
        self.data["X_test"] = X_test
        self.data["y_train"] = y_train
        self.data["y_val"] = y_val
        self.data["y_test"] = y_test
        
        # Store sensitive attributes separately
        sensitive_data = {}
        for attr in sensitive_attributes:
            sensitive_data[attr] = self.data["features"][attr].values
        
        self.data["sensitive_attributes"] = sensitive_data
        
        logger.info("Data preprocessing completed")
    
    def train_model(self) -> None:
        """Train the machine learning model."""
        logger.info("Training model")
        
        if "X_train" not in self.data or "y_train" not in self.data:
            raise ValueError("Data must be preprocessed before training")
        
        # Get model configuration
        model_config = self.config.model
        
        # Initialize model
        if model_config.name == "random_forest":
            self.model = RandomForestClassifier(**model_config.params)
        elif model_config.name == "logistic_regression":
            self.model = LogisticRegression(**model_config.params)
        else:
            raise ValueError(f"Unsupported model: {model_config.name}")
        
        # Train model
        self.model.fit(self.data["X_train"], self.data["y_train"])
        
        # Make predictions
        y_pred_train = self.model.predict(self.data["X_train"])
        y_pred_val = self.model.predict(self.data["X_val"])
        y_pred_test = self.model.predict(self.data["X_test"])
        
        # Store predictions
        self.data["y_pred_train"] = y_pred_train
        self.data["y_pred_val"] = y_pred_val
        self.data["y_pred_test"] = y_pred_test
        
        # Calculate basic metrics
        train_accuracy = accuracy_score(self.data["y_train"], y_pred_train)
        val_accuracy = accuracy_score(self.data["y_val"], y_pred_val)
        test_accuracy = accuracy_score(self.data["y_test"], y_pred_test)
        
        logger.info(f"Model training completed - Train: {train_accuracy:.4f}, "
                   f"Val: {val_accuracy:.4f}, Test: {test_accuracy:.4f}")
    
    def evaluate_fairness(self) -> None:
        """Evaluate model fairness."""
        logger.info("Evaluating model fairness")
        
        if self.model is None:
            raise ValueError("Model must be trained before fairness evaluation")
        
        # Initialize fairness evaluator
        sensitive_attributes = self.data["metadata"]["sensitive_attributes"]
        self.fairness_evaluator = FairnessEvaluator(sensitive_attributes)
        
        # Get predictions and probabilities
        y_test = self.data["y_test"]
        y_pred_test = self.data["y_pred_test"]
        
        # Get probabilities if available
        y_proba_test = None
        if hasattr(self.model, "predict_proba"):
            y_proba_test = self.model.predict_proba(self.data["X_test"])[:, 1]
        
        # Calculate comprehensive fairness metrics
        fairness_results = self.fairness_evaluator.calculate_comprehensive_fairness(
            y_test,
            y_pred_test,
            y_proba_test,
            self.data["sensitive_attributes"],
        )
        
        # Get fairness summary
        fairness_summary = self.fairness_evaluator.get_fairness_summary(fairness_results)
        
        # Store results
        self.results["fairness"] = {
            "detailed": fairness_results,
            "summary": fairness_summary,
        }
        
        logger.info("Fairness evaluation completed")
    
    def evaluate_explainability(self) -> None:
        """Evaluate model explainability."""
        logger.info("Evaluating model explainability")
        
        if self.model is None:
            raise ValueError("Model must be trained before explainability evaluation")
        
        # Initialize explainability evaluator
        feature_names = self.data["metadata"]["feature_names"]
        self.explainability_evaluator = ExplainabilityEvaluator(self.model, feature_names)
        
        # Get comprehensive explanations
        explanations = self.explainability_evaluator.get_comprehensive_explanations(
            self.data["X_test"],
            self.data["y_test"],
            self.data["X_train"],
        )
        
        # Compare explanations
        comparison = self.explainability_evaluator.compare_explanations(explanations)
        
        # Store results
        self.results["explainability"] = {
            "explanations": explanations,
            "comparison": comparison,
        }
        
        logger.info("Explainability evaluation completed")
    
    def evaluate_performance(self) -> None:
        """Evaluate model performance."""
        logger.info("Evaluating model performance")
        
        if self.model is None:
            raise ValueError("Model must be trained before performance evaluation")
        
        # Get predictions
        y_test = self.data["y_test"]
        y_pred_test = self.data["y_pred_test"]
        
        # Calculate performance metrics
        performance_metrics = {
            "accuracy": accuracy_score(y_test, y_pred_test),
            "precision": precision_score(y_test, y_pred_test, average="weighted"),
            "recall": recall_score(y_test, y_pred_test, average="weighted"),
            "f1": f1_score(y_test, y_pred_test, average="weighted"),
        }
        
        # Add AUC if probabilities available
        if hasattr(self.model, "predict_proba"):
            y_proba_test = self.model.predict_proba(self.data["X_test"])[:, 1]
            performance_metrics["auc"] = roc_auc_score(y_test, y_proba_test)
        
        # Store results
        self.results["performance"] = performance_metrics
        
        logger.info("Performance evaluation completed")
    
    def run_complete_evaluation(self) -> Dict[str, Any]:
        """Run complete AI ethics evaluation pipeline.
        
        Returns:
            Dictionary containing all evaluation results
        """
        logger.info("Starting complete AI ethics evaluation")
        
        try:
            # Generate data
            self.generate_data()
            
            # Preprocess data
            self.preprocess_data()
            
            # Train model
            self.train_model()
            
            # Evaluate performance
            self.evaluate_performance()
            
            # Evaluate fairness
            self.evaluate_fairness()
            
            # Evaluate explainability
            self.evaluate_explainability()
            
            logger.info("Complete AI ethics evaluation finished successfully")
            
            return self.results
            
        except Exception as e:
            logger.error(f"Error in complete evaluation: {e}")
            raise
    
    def get_summary_report(self) -> Dict[str, Any]:
        """Get summary report of all evaluations.
        
        Returns:
            Dictionary containing summary report
        """
        if not self.results:
            raise ValueError("No evaluation results available. Run evaluation first.")
        
        summary = {
            "model_info": {
                "type": self.config.model.name,
                "parameters": self.config.model.params,
            },
            "dataset_info": {
                "n_samples": self.data["metadata"]["n_samples"],
                "n_features": self.data["metadata"]["n_features"],
                "n_classes": self.data["metadata"]["n_classes"],
                "sensitive_attributes": self.data["metadata"]["sensitive_attributes"],
            },
            "performance": self.results.get("performance", {}),
            "fairness_summary": self.results.get("fairness", {}).get("summary", {}),
            "explainability_summary": self.results.get("explainability", {}).get("comparison", {}),
        }
        
        return summary
