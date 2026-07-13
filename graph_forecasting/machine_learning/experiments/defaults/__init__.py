"""
Default configurations for experiments.

This package provides default configurations for:
- Model architectures (model_config)
- Task definitions (task_config)
- ML training hyperparameters (ml_config)
- Feature selection (feature_config)
- Cross-validation settings (cv_config)
"""

from .model_config import (
    ModelConfig,
    DEFAULT_HETERO_GAT_CONFIG,
    DEFAULT_MPNN_CONFIG,
    DEFAULT_LSTM_MPNN_CONFIG,
    DEFAULT_BASE_GCN_CONFIG,
    DEFAULT_BASE_GCN_LSTM_CONFIG,
    DEFAULT_VARIANT_GNN_CONFIG,
    DEFAULT_VARIANT_GNN_LSTM_CONFIG,
)
from .task_config import (
    TaskDefinition,
    DEFAULT_LINK_PREDICTION_TASK,
    DEFAULT_REGION_PREDICTION_TASK,
    DEFAULT_VARIANT_PREDICTION_TASK,
)
from .ml_config import MLConfig, DEFAULT_ML_CONFIG
from .feature_config import FeatureConfig, DEFAULT_FEATURE_CONFIG
from .cv_config import CVConfig, DEFAULT_CV_CONFIG

__all__ = [
    # Classes
    "ModelConfig",
    "TaskDefinition",
    "MLConfig",
    "FeatureConfig",
    "CVConfig",
    # Default model configs
    "DEFAULT_HETERO_GAT_CONFIG",
    "DEFAULT_MPNN_CONFIG",
    "DEFAULT_LSTM_MPNN_CONFIG",
    "DEFAULT_BASE_GCN_CONFIG",
    "DEFAULT_BASE_GCN_LSTM_CONFIG",
    "DEFAULT_VARIANT_GNN_CONFIG",
    "DEFAULT_VARIANT_GNN_LSTM_CONFIG",
    # Default task configs
    "DEFAULT_LINK_PREDICTION_TASK",
    "DEFAULT_REGION_PREDICTION_TASK",
    "DEFAULT_VARIANT_PREDICTION_TASK",
    # Default other configs
    "DEFAULT_ML_CONFIG",
    "DEFAULT_FEATURE_CONFIG",
    "DEFAULT_CV_CONFIG",
]

