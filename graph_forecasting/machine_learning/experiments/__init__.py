"""
Experiment management system.

This package provides a complete system for defining, running, and managing
machine learning experiments with structured configurations, cross-validation,
and SLURM integration.

Main components:
- config: ExperimentConfig and validation
- defaults: Default configurations (model, task, ML, feature, CV)
- registry: Experiment definitions and registry
- runner: ExperimentRunner for executing experiments
- features: Feature selection utilities
- slurm_submit: SLURM job submission
- analysis_config: AnalysisConfig for multi-experiment comparisons
- analysis_registry: Analysis definitions and registry

Usage:
    # Run experiment locally
    python -m machine_learning.experiments.run_experiment baseline_hetero_gat
    
    # Submit experiments to SLURM
    python -m machine_learning.experiments.submit_all --experiments baseline_hetero_gat
    
    # List available experiments
    python -m machine_learning.experiments.run_experiment --list
    
    # Submit an analysis (multiple experiments with repeated runs)
    python -m machine_learning.experiments.submit_analysis --analysis link_prediction_comparison
    
    # Check analysis status
    python -m machine_learning.experiments.check_analysis_status --analysis link_prediction_comparison
    
    # Aggregate analysis results
    python -m machine_learning.experiments.aggregate_analysis --analysis link_prediction_comparison

For detailed documentation, see docs/experiments.mkd and ANALYSES.md
"""

from .config import ExperimentConfig, validate_experiment_config
from .registry import (
    EXPERIMENTS,
    get_experiment,
    list_experiments,
    print_experiment_info,
)
from .runner import ExperimentRunner
from .features import (
    resolve_feature_indices,
    get_feature_set_info,
    REGION_FEATURE_SETS,
    VARIANT_FEATURE_SETS,
    EDGE_FEATURE_SETS,
)
from .slurm_submit import SlurmSubmitter, SlurmConfig

# Analysis system
from .analysis_config import AnalysisConfig, ExperimentInAnalysis
from .analysis_registry import (
    ANALYSES,
    get_analysis,
    list_analyses,
    print_analysis_info,
)

# Import defaults for convenience
from .defaults import (
    ModelConfig,
    TaskDefinition,
    MLConfig,
    FeatureConfig,
    CVConfig,
    DEFAULT_HETERO_GAT_CONFIG,
    DEFAULT_LINK_PREDICTION_TASK,
    DEFAULT_REGION_PREDICTION_TASK,
    DEFAULT_VARIANT_PREDICTION_TASK,
    DEFAULT_ML_CONFIG,
    DEFAULT_FEATURE_CONFIG,
    DEFAULT_CV_CONFIG,
)

__all__ = [
    # Core classes
    "ExperimentConfig",
    "ExperimentRunner",
    "SlurmSubmitter",
    "SlurmConfig",
    # Registry functions
    "EXPERIMENTS",
    "get_experiment",
    "list_experiments",
    "print_experiment_info",
    # Analysis system
    "AnalysisConfig",
    "ExperimentInAnalysis",
    "ANALYSES",
    "get_analysis",
    "list_analyses",
    "print_analysis_info",
    # Feature utilities
    "resolve_feature_indices",
    "get_feature_set_info",
    "REGION_FEATURE_SETS",
    "VARIANT_FEATURE_SETS",
    "EDGE_FEATURE_SETS",
    # Config classes
    "ModelConfig",
    "TaskDefinition",
    "MLConfig",
    "FeatureConfig",
    "CVConfig",
    # Default configs
    "DEFAULT_HETERO_GAT_CONFIG",
    "DEFAULT_GAT_CONFIG",
    "DEFAULT_HETERO_MPNN_LSTM_CONFIG",
    "DEFAULT_LINK_PREDICTION_TASK",
    "DEFAULT_REGION_PREDICTION_TASK",
    "DEFAULT_VARIANT_PREDICTION_TASK",
    "DEFAULT_ML_CONFIG",
    "DEFAULT_FEATURE_CONFIG",
    "DEFAULT_CV_CONFIG",
    # Validation
    "validate_experiment_config",
]

