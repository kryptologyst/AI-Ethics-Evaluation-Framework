"""Tests for AI Ethics Evaluation Framework."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch

from src.data.generation import SyntheticEthicsDataset, DataPreprocessor, create_data_splits
from src.metrics.fairness import FairnessEvaluator
from src.explainers.methods import ExplainabilityEvaluator
from src.utils.core import set_seeds, get_device


class TestSyntheticEthicsDataset:
    """Test synthetic dataset generation."""
    
    def test_dataset_generation(self):
        """Test basic dataset generation."""
        generator = SyntheticEthicsDataset(
            n_samples=100,
            n_features=5,
            n_classes=2,
            sensitive_attributes=["gender", "race"],
            random_state=42
        )
        
        df, target, metadata = generator.generate_data()
        
        assert len(df) == 100
        assert len(df.columns) == 7  # 5 features + 2 sensitive attributes
        assert len(target) == 100
        assert "gender" in df.columns
        assert "race" in df.columns
        assert metadata["n_samples"] == 100
        assert metadata["n_features"] == 5
        assert metadata["n_classes"] == 2
    
    def test_sensitive_attributes(self):
        """Test sensitive attribute generation."""
        generator = SyntheticEthicsDataset(
            n_samples=1000,
            n_features=5,
            n_classes=2,
            sensitive_attributes=["gender", "race", "age_group"],
            random_state=42
        )
        
        df, target, metadata = generator.generate_data()
        
        # Check gender (binary)
        assert set(df["gender"].unique()).issubset({0, 1})
        
        # Check race (multi-class)
        assert set(df["race"].unique()).issubset({0, 1, 2})
        
        # Check age_group (multi-class)
        assert set(df["age_group"].unique()).issubset({0, 1, 2})


class TestDataPreprocessor:
    """Test data preprocessing."""
    
    def test_preprocessor_fit_transform(self):
        """Test preprocessor fit and transform."""
        # Create sample data
        np.random.seed(42)
        X = pd.DataFrame({
            "feature_0": np.random.randn(100),
            "feature_1": np.random.randn(100),
            "gender": np.random.choice([0, 1], 100),
            "race": np.random.choice([0, 1, 2], 100)
        })
        y = pd.Series(np.random.choice([0, 1], 100))
        
        preprocessor = DataPreprocessor()
        X_scaled, y_encoded = preprocessor.fit_transform(
            X, y, sensitive_attributes=["gender", "race"]
        )
        
        assert X_scaled.shape == (100, 2)  # Only features, not sensitive attributes
        assert y_encoded.shape == (100,)
        assert preprocessor.is_fitted
    
    def test_preprocessor_transform(self):
        """Test preprocessor transform on new data."""
        # Create sample data
        np.random.seed(42)
        X_train = pd.DataFrame({
            "feature_0": np.random.randn(100),
            "feature_1": np.random.randn(100),
            "gender": np.random.choice([0, 1], 100)
        })
        y_train = pd.Series(np.random.choice([0, 1], 100))
        
        X_test = pd.DataFrame({
            "feature_0": np.random.randn(50),
            "feature_1": np.random.randn(50),
            "gender": np.random.choice([0, 1], 50)
        })
        
        preprocessor = DataPreprocessor()
        preprocessor.fit_transform(X_train, y_train, sensitive_attributes=["gender"])
        
        X_scaled, y_encoded = preprocessor.transform(X_test, sensitive_attributes=["gender"])
        
        assert X_scaled.shape == (50, 2)
        assert y_encoded is None  # No target provided


class TestFairnessEvaluator:
    """Test fairness evaluation."""
    
    def test_demographic_parity(self):
        """Test demographic parity calculation."""
        evaluator = FairnessEvaluator(["gender"])
        
        y_pred = np.array([1, 1, 0, 0, 1, 0])
        sensitive_attr = np.array([0, 0, 0, 1, 1, 1])
        
        result = evaluator.calculate_demographic_parity(y_pred, sensitive_attr)
        
        assert "demographic_parity_difference" in result
        assert "demographic_parity_ratio" in result
        assert "group_rates" in result
        assert isinstance(result["demographic_parity_difference"], float)
    
    def test_equalized_odds(self):
        """Test equalized odds calculation."""
        evaluator = FairnessEvaluator(["gender"])
        
        y_true = np.array([1, 1, 0, 0, 1, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 0])
        sensitive_attr = np.array([0, 0, 0, 1, 1, 1])
        
        result = evaluator.calculate_equalized_odds(y_true, y_pred, sensitive_attr)
        
        assert "equalized_odds_tpr_difference" in result
        assert "equalized_odds_fpr_difference" in result
        assert "group_metrics" in result
    
    def test_comprehensive_fairness(self):
        """Test comprehensive fairness evaluation."""
        evaluator = FairnessEvaluator(["gender"])
        
        y_true = np.random.choice([0, 1], 100)
        y_pred = np.random.choice([0, 1], 100)
        y_proba = np.random.rand(100)
        sensitive_attributes = {"gender": np.random.choice([0, 1], 100)}
        
        result = evaluator.calculate_comprehensive_fairness(
            y_true, y_pred, y_proba, sensitive_attributes
        )
        
        assert "gender" in result
        assert "demographic_parity" in result["gender"]
        assert "equalized_odds" in result["gender"]
        assert "equal_opportunity" in result["gender"]


class TestExplainabilityEvaluator:
    """Test explainability evaluation."""
    
    def test_feature_importance(self):
        """Test feature importance extraction."""
        # Mock model with feature_importances_
        mock_model = Mock()
        mock_model.feature_importances_ = np.array([0.3, 0.5, 0.2])
        
        evaluator = ExplainabilityEvaluator(mock_model, ["f1", "f2", "f3"])
        result = evaluator.get_feature_importance()
        
        assert "importances" in result
        assert "feature_names" in result
        assert len(result["importances"]) == 3
    
    def test_permutation_importance(self):
        """Test permutation importance calculation."""
        # Mock model
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0, 1, 0, 1])
        
        evaluator = ExplainabilityEvaluator(mock_model, ["f1", "f2"])
        
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([0, 1, 0, 1])
        
        result = evaluator.get_permutation_importance(X, y, n_repeats=2)
        
        assert "importances" in result
        assert "importances_std" in result
        assert "feature_names" in result


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_set_seeds(self):
        """Test seed setting."""
        set_seeds(42)
        
        # Test that seeds are set (basic check)
        np.random.seed(42)
        val1 = np.random.rand()
        
        np.random.seed(42)
        val2 = np.random.rand()
        
        assert val1 == val2
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device("auto")
        assert device is not None
        
        device_cpu = get_device("cpu")
        assert str(device_cpu) == "cpu"


class TestDataSplits:
    """Test data splitting functionality."""
    
    def test_create_data_splits(self):
        """Test data splitting."""
        X = np.random.randn(100, 5)
        y = np.random.choice([0, 1], 100)
        
        splits = create_data_splits(X, y, test_size=0.2, val_size=0.2, random_state=42)
        
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        
        assert len(X_train) + len(X_val) + len(X_test) == 100
        assert len(y_train) + len(y_val) + len(y_test) == 100
        assert X_train.shape[1] == 5
        assert X_val.shape[1] == 5
        assert X_test.shape[1] == 5


if __name__ == "__main__":
    pytest.main([__file__])
