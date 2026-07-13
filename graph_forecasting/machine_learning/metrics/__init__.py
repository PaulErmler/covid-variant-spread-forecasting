"""
Metrics for evaluating prediction tasks.

Metric types:
- Regression: MSE, MAE, MALE
- Classification: Accuracy, AUC-ROC, Precision, Recall
- Link Prediction: EdgeAccuracy, EdgePrecision, EdgeRecall, EdgeF1, EdgeMCC
- First-Time Edge: FirstTimeEdgeAccuracy, FirstTimeEdgePrecision, FirstTimeEdgeRecall, FirstTimeEdgeF1, FirstTimeEdgeMCC
"""

from .base_metric import Metric
from .regression import MSE, MAE, MALE
from .classification import Accuracy, AUCROC, Precision, Recall
from .link_prediction import (
    EdgeAccuracy,
    EdgePrecision,
    EdgeRecall,
    EdgeF1,
    EdgeMCC,
    FirstTimeEdgeAccuracy,
    FirstTimeEdgePrecision,
    FirstTimeEdgeRecall,
    FirstTimeEdgeF1,
    FirstTimeEdgeMCC,
)
from .metric_registry import create_metric, create_metrics, METRIC_REGISTRY

__all__ = [
    "Metric",
    "MSE",
    "MAE",
    "MALE",
    "Accuracy",
    "AUCROC",
    "Precision",
    "Recall",
    "EdgeAccuracy",
    "EdgePrecision",
    "EdgeRecall",
    "EdgeF1",
    "EdgeMCC",
    "FirstTimeEdgeAccuracy",
    "FirstTimeEdgePrecision",
    "FirstTimeEdgeRecall",
    "FirstTimeEdgeF1",
    "FirstTimeEdgeMCC",
    "create_metric",
    "create_metrics",
    "METRIC_REGISTRY",
]
