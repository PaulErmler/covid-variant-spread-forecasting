"""
Experiment configuration.

Provides ExperimentConfig dataclass that combines all configuration aspects
for a complete experiment definition.
"""

from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any
import json

from .defaults import (
    ModelConfig,
    TaskDefinition,
    MLConfig,
    FeatureConfig,
    CVConfig,
)


@dataclass
class ExperimentConfig:
    """
    Complete configuration for an experiment.
    
    Attributes:
        name: Unique experiment identifier
        model_type: Model architecture type ("BaseGCN", "BaseGCN_LSTM",
            "VariantGNN", "VariantGNN_LSTM", "LastModel").
            See machine_learning/models/__init__.py.
        model_config: Model architecture configuration
        task_configs: List of tasks to train on
        ml_config: Training hyperparameters
        feature_config: Feature selection configuration
        cv_config: Cross-validation settings
        description: Optional human-readable description
    """
    name: str
    model_type: str
    model_config: ModelConfig
    task_configs: List[TaskDefinition]
    ml_config: MLConfig
    feature_config: FeatureConfig
    cv_config: CVConfig
    description: Optional[str] = None
    
    def __post_init__(self):
        """Validate experiment configuration."""
        validate_experiment_config(self)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


def validate_experiment_config(config: ExperimentConfig) -> None:
    """
    Validate experiment configuration.
    
    Args:
        config: ExperimentConfig to validate
        
    Raises:
        ValueError: If configuration is invalid
    """
    # Validate model type. Canonical names match what `models.factory.create_model`
    # accepts; see machine_learning/models/__init__.py for the model hierarchy.
    valid_model_types = [
        "BaseGCN",
        "VariantGNN",
        "BaseGCN_LSTM",
        "VariantGNN_LSTM",
        "LastModel",
    ]
    if config.model_type not in valid_model_types:
        raise ValueError(
            f"Invalid model type: {config.model_type}. "
            f"Supported types: {', '.join(valid_model_types)}"
        )
    
    # Validate tasks
    if not config.task_configs:
        raise ValueError("At least one task must be specified")
    
    for task in config.task_configs:
        if not task.horizons:
            raise ValueError(f"Task {task.name} must have at least one horizon")
    
    # Validate CV config
    if config.cv_config.initial_train_size < 1:
        raise ValueError("initial_train_size must be >= 1")
    
    if config.cv_config.val_size < 1:
        raise ValueError("val_size must be >= 1")
    
    if config.cv_config.test_size < 1:
        raise ValueError("test_size must be >= 1")

