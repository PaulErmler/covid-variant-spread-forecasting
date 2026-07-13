"""
Analysis configuration.

Provides dataclasses for defining analyses that combine multiple experiments
with experiment-specific repeated runs for confidence interval estimation.
"""

from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any
import json


@dataclass
class ExperimentInAnalysis:
    """
    An experiment within an analysis with run configuration.
    
    Attributes:
        name: Experiment name from the experiment registry
        num_runs: Number of repeated runs for this experiment (default: 5)
                  Use 1 for deterministic models (e.g., persistence baseline)
                  Use 5+ for stochastic models (e.g., neural networks)
    """
    name: str
    num_runs: int = 5
    
    def __post_init__(self):
        """Validate configuration."""
        if self.num_runs < 1:
            raise ValueError(f"num_runs must be >= 1, got {self.num_runs}")


@dataclass
class AnalysisConfig:
    """
    Complete configuration for an analysis.
    
    An analysis combines multiple experiments, each potentially run multiple times,
    to enable statistical comparison with confidence intervals.
    
    Attributes:
        name: Unique analysis identifier
        experiments: List of experiments with per-experiment num_runs
        description: Optional human-readable description
    
    Example:
        AnalysisConfig(
            name="baseline_comparison",
            experiments=[
                ExperimentInAnalysis("baseline_link_prediction", num_runs=1),
                ExperimentInAnalysis("baseline_hetero_gat", num_runs=5),
            ],
            description="Compare persistence baseline vs HeteroGAT"
        )
    """
    name: str
    experiments: List[ExperimentInAnalysis]
    description: Optional[str] = None
    # Optional parent "study" folder under artifacts/analyses/ that groups several related analyses (e.g. all case_prediction_h* horizons). None -> no grouping.
    group: Optional[str] = None

    def __post_init__(self):
        """Validate analysis configuration."""
        validate_analysis_config(self)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    def total_runs(self) -> int:
        """Total number of runs across all experiments."""
        return sum(exp.num_runs for exp in self.experiments)
    
    def experiment_names(self) -> List[str]:
        """List of experiment names in this analysis."""
        return [exp.name for exp in self.experiments]


def validate_analysis_config(config: AnalysisConfig) -> None:
    """
    Validate analysis configuration.
    
    Args:
        config: AnalysisConfig to validate
        
    Raises:
        ValueError: If configuration is invalid
    """
    # Validate name
    if not config.name:
        raise ValueError("Analysis name cannot be empty")
    
    # Validate experiments
    if not config.experiments:
        raise ValueError("At least one experiment must be specified")
    
    # Check for duplicate experiment names
    exp_names = [exp.name for exp in config.experiments]
    if len(exp_names) != len(set(exp_names)):
        raise ValueError(f"Duplicate experiment names found: {exp_names}")


