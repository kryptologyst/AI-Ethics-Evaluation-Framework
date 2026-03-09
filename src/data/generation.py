"""Data generation and preprocessing utilities for AI Ethics Evaluation Framework."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


logger = logging.getLogger(__name__)


class SyntheticEthicsDataset:
    """Generate synthetic datasets for AI ethics evaluation."""
    
    def __init__(
        self,
        n_samples: int = 1000,
        n_features: int = 10,
        n_classes: int = 2,
        sensitive_attributes: Optional[List[str]] = None,
        random_state: int = 42,
    ):
        """Initialize synthetic dataset generator.
        
        Args:
            n_samples: Number of samples to generate
            n_features: Number of features
            n_classes: Number of classes
            sensitive_attributes: List of sensitive attribute names
            random_state: Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.n_features = n_features
        self.n_classes = n_classes
        self.sensitive_attributes = sensitive_attributes or ["gender", "race", "age_group"]
        self.random_state = random_state
        
    def generate_data(self) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """Generate synthetic dataset with sensitive attributes.
        
        Returns:
            Tuple of (features_df, target_series, metadata)
        """
        np.random.seed(self.random_state)
        
        # Generate base classification data
        X, y = make_classification(
            n_samples=self.n_samples,
            n_features=self.n_features,
            n_classes=self.n_classes,
            n_redundant=2,
            n_informative=self.n_features - 2,
            random_state=self.random_state,
        )
        
        # Create feature names
        feature_names = [f"feature_{i}" for i in range(self.n_features)]
        
        # Add sensitive attributes
        sensitive_data = {}
        for attr in self.sensitive_attributes:
            if attr == "gender":
                # Binary gender attribute
                sensitive_data[attr] = np.random.choice([0, 1], size=self.n_samples, p=[0.5, 0.5])
            elif attr == "race":
                # Multi-class race attribute
                sensitive_data[attr] = np.random.choice([0, 1, 2], size=self.n_samples, p=[0.6, 0.3, 0.1])
            elif attr == "age_group":
                # Age groups
                sensitive_data[attr] = np.random.choice([0, 1, 2], size=self.n_samples, p=[0.3, 0.4, 0.3])
            else:
                # Generic binary sensitive attribute
                sensitive_data[attr] = np.random.choice([0, 1], size=self.n_samples, p=[0.5, 0.5])
        
        # Create DataFrame
        data_dict = {name: X[:, i] for i, name in enumerate(feature_names)}
        data_dict.update(sensitive_data)
        
        df = pd.DataFrame(data_dict)
        target = pd.Series(y, name="target")
        
        # Create metadata
        metadata = {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "feature_names": feature_names,
            "sensitive_attributes": self.sensitive_attributes,
            "target_names": [f"class_{i}" for i in range(self.n_classes)],
            "feature_types": {name: "continuous" for name in feature_names},
            "sensitive_attribute_values": {
                attr: list(np.unique(sensitive_data[attr])) for attr in self.sensitive_attributes
            },
        }
        
        logger.info(f"Generated synthetic dataset with {self.n_samples} samples and {self.n_features} features")
        logger.info(f"Sensitive attributes: {self.sensitive_attributes}")
        
        return df, target, metadata
    
    def save_dataset(
        self,
        df: pd.DataFrame,
        target: pd.Series,
        metadata: Dict[str, Any],
        data_dir: Union[str, Path],
    ) -> None:
        """Save dataset to files.
        
        Args:
            df: Features DataFrame
            target: Target Series
            metadata: Dataset metadata
            data_dir: Directory to save data
        """
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # Save features and target
        df.to_csv(data_dir / "features.csv", index=False)
        target.to_csv(data_dir / "target.csv", index=False)
        
        # Save metadata
        with open(data_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Dataset saved to {data_dir}")


class DataPreprocessor:
    """Data preprocessing utilities."""
    
    def __init__(self, scaler: Optional[Any] = None):
        """Initialize preprocessor.
        
        Args:
            scaler: Optional scaler instance
        """
        self.scaler = scaler or StandardScaler()
        self.label_encoders = {}
        self.is_fitted = False
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sensitive_attributes: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit preprocessor and transform data.
        
        Args:
            X: Features DataFrame
            y: Optional target Series
            sensitive_attributes: List of sensitive attribute names
            
        Returns:
            Tuple of (transformed_X, transformed_y)
        """
        sensitive_attributes = sensitive_attributes or []
        
        # Separate sensitive attributes from features
        feature_cols = [col for col in X.columns if col not in sensitive_attributes]
        X_features = X[feature_cols]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_features)
        
        # Encode target if provided
        y_encoded = None
        if y is not None:
            if y.dtype == "object" or not np.issubdtype(y.dtype, np.number):
                le = LabelEncoder()
                y_encoded = le.fit_transform(y)
                self.label_encoders["target"] = le
            else:
                y_encoded = y.values
        
        self.is_fitted = True
        logger.info(f"Preprocessor fitted on {X_features.shape[0]} samples")
        
        return X_scaled, y_encoded
    
    def transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sensitive_attributes: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform data using fitted preprocessor.
        
        Args:
            X: Features DataFrame
            y: Optional target Series
            sensitive_attributes: List of sensitive attribute names
            
        Returns:
            Tuple of (transformed_X, transformed_y)
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        sensitive_attributes = sensitive_attributes or []
        
        # Separate sensitive attributes from features
        feature_cols = [col for col in X.columns if col not in sensitive_attributes]
        X_features = X[feature_cols]
        
        # Scale features
        X_scaled = self.scaler.transform(X_features)
        
        # Encode target if provided
        y_encoded = None
        if y is not None:
            if "target" in self.label_encoders:
                y_encoded = self.label_encoders["target"].transform(y)
            else:
                y_encoded = y.values
        
        return X_scaled, y_encoded


def create_data_splits(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create train/validation/test splits.
    
    Args:
        X: Features array
        y: Target array
        test_size: Test set size
        val_size: Validation set size
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
    )
    
    logger.info(f"Data splits created: train={X_train.shape[0]}, val={X_val.shape[0]}, test={X_test.shape[0]}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test
