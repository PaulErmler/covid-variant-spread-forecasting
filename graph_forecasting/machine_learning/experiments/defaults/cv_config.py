"""
Default cross-validation configurations.

Provides CVConfig dataclass for cross-validation settings including holdout support.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class CVConfig:
    """
    Configuration for cross-validation.
    
    Attributes:
        initial_train_size: Initial training set size for expanding window
        val_size: Validation set size (constant across folds)
        test_size: Test set size (constant across folds)
        step_size: How much to expand training set between folds
        max_folds: Maximum number of folds to run (None = all possible)
        use_holdout: Whether to evaluate on holdout set after regular CV
    
    Holdout Evaluation:
        The system automatically infers which graphs are in the holdout set
        based on the graph's is_holdout attribute. This is determined from
        the COVID-19 phases loaded from the phases CSV.
        
        When use_holdout=True, the experiment will:
        1. First run regular CV on non-holdout graphs
        2. Then run evaluation on holdout graphs with expanding window
        
        A graph is in the holdout set if the current graph has is_holdout=True.
        
        The holdout set allows final model evaluation on completely
        unseen data after model selection is complete.
    """
    initial_train_size: int = 7
    val_size: int = 1
    test_size: int = 1
    step_size: int = 1
    max_folds: Optional[int] = None
    use_holdout: bool = False


DEFAULT_CV_CONFIG = CVConfig()

