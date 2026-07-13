"""
Metric registry for creating metrics by name.

This module provides a factory function to create metrics from string names,
enabling config-driven metric selection.
"""

from typing import Dict, Type, List

from .base_metric import Metric
from .regression import MSE, MAE, MALE
from .classification import Accuracy, AUCROC, Precision, Recall
from .link_prediction import (
    EdgeAccuracy, EdgePrecision, EdgeRecall, EdgeF1, EdgeMCC,
    FirstTimeEdgeAccuracy, FirstTimeEdgePrecision, FirstTimeEdgeRecall,
    FirstTimeEdgeF1, FirstTimeEdgeMCC,
)
from ..config import (
    METRIC_MSE,
    METRIC_MAE,
    METRIC_MALE,
    METRIC_ACCURACY,
    METRIC_AUC_ROC,
    METRIC_PRECISION,
    METRIC_RECALL,
    METRIC_EDGE_ACCURACY,
    METRIC_EDGE_PRECISION,
    METRIC_EDGE_RECALL,
    METRIC_EDGE_F1,
    METRIC_EDGE_MCC,
    METRIC_FIRST_TIME_EDGE_ACCURACY,
    METRIC_FIRST_TIME_EDGE_PRECISION,
    METRIC_FIRST_TIME_EDGE_RECALL,
    METRIC_FIRST_TIME_EDGE_F1,
    METRIC_FIRST_TIME_EDGE_MCC,
)


# Registry mapping metric names to their classes
METRIC_REGISTRY: Dict[str, Type[Metric]] = {
    METRIC_MSE: MSE,
    METRIC_MAE: MAE,
    METRIC_MALE: MALE,
    METRIC_ACCURACY: Accuracy,
    METRIC_AUC_ROC: AUCROC,
    METRIC_PRECISION: Precision,
    METRIC_RECALL: Recall,
    METRIC_EDGE_ACCURACY: EdgeAccuracy,
    METRIC_EDGE_PRECISION: EdgePrecision,
    METRIC_EDGE_RECALL: EdgeRecall,
    METRIC_EDGE_F1: EdgeF1,
    METRIC_EDGE_MCC: EdgeMCC,
    METRIC_FIRST_TIME_EDGE_ACCURACY: FirstTimeEdgeAccuracy,
    METRIC_FIRST_TIME_EDGE_PRECISION: FirstTimeEdgePrecision,
    METRIC_FIRST_TIME_EDGE_RECALL: FirstTimeEdgeRecall,
    METRIC_FIRST_TIME_EDGE_F1: FirstTimeEdgeF1,
    METRIC_FIRST_TIME_EDGE_MCC: FirstTimeEdgeMCC,
}


def create_metric(name: str, **kwargs) -> Metric:
    """
    Create a metric instance by name.
    
    Args:
        name: Name of the metric (e.g., "mse", "accuracy").
        **kwargs: Additional arguments passed to the metric constructor.
    
    Returns:
        Metric instance.
    
    Raises:
        ValueError: If the metric name is not registered.
    
    Example:
        >>> mse = create_metric("mse")
        >>> accuracy = create_metric("accuracy", threshold=0.7)
    """
    if name not in METRIC_REGISTRY:
        available = ", ".join(sorted(METRIC_REGISTRY.keys()))
        raise ValueError(
            f"Unknown metric: '{name}'. Available metrics: {available}"
        )
    
    metric_class = METRIC_REGISTRY[name]
    return metric_class(**kwargs)


def create_metrics(names: List[str], **kwargs) -> List[Metric]:
    """
    Create multiple metric instances by name.
    
    Args:
        names: List of metric names.
        **kwargs: Additional arguments passed to all metric constructors.
    
    Returns:
        List of Metric instances.
    
    Example:
        >>> metrics = create_metrics(["mse", "mae", "male"])
    """
    return [create_metric(name, **kwargs) for name in names]


def register_metric(name: str, metric_class: Type[Metric]) -> None:
    """
    Register a custom metric class.
    
    Args:
        name: Name to register the metric under.
        metric_class: Metric class to register.
    
    Example:
        >>> class MyCustomMetric(Metric):
        ...     ...
        >>> register_metric("my_custom", MyCustomMetric)
    """
    METRIC_REGISTRY[name] = metric_class


def list_available_metrics() -> List[str]:
    """
    List all available metric names.
    
    Returns:
        Sorted list of registered metric names.
    """
    return sorted(METRIC_REGISTRY.keys())
