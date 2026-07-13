"""
Machine Learning module for COVID-19 variant prediction.

This module provides:
- Task abstractions for different prediction types (node, link, edge attribute)
- Metric implementations for evaluation
- Model architectures for heterogeneous graph neural networks
- Data loading and batching utilities
- Training utilities with early stopping
- Evaluation framework with cross-validation
"""

from . import tasks
from . import metrics
from . import models
from . import data
from . import evaluation
from . import training

__all__ = ["tasks", "metrics", "models", "data", "evaluation", "training"]

