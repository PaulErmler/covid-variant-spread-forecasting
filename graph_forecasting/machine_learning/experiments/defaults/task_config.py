"""
Default task configurations.

Provides TaskDefinition dataclass and default task configurations.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List

from ...config import (
    TASK_TYPE_NODE_PREDICTION,
    TASK_TYPE_LINK_PREDICTION,
    LOSS_MSE,
    LOSS_BCE_WITH_LOGITS,
    METRIC_MSE,
    METRIC_MAE,
    METRIC_MALE,
    METRIC_EDGE_ACCURACY,
    METRIC_EDGE_PRECISION,
    METRIC_EDGE_RECALL,
    METRIC_FIRST_TIME_EDGE_ACCURACY,
    METRIC_FIRST_TIME_EDGE_PRECISION,
    METRIC_FIRST_TIME_EDGE_RECALL,
    METRIC_EDGE_F1,
    METRIC_EDGE_MCC,
    METRIC_FIRST_TIME_EDGE_F1,
    METRIC_FIRST_TIME_EDGE_MCC,
)


@dataclass
class TaskDefinition:
    """
    Definition of a prediction task.
    
    Attributes:
        name: Task identifier
        task_type: Type of task (node_prediction, link_prediction, edge_attribute)
        target_node_type: Node type for node prediction tasks
        target_edge_type: Edge type tuple for link/edge prediction tasks
        target_columns: Column names to predict (empty = all)
        horizons: Prediction horizons (indices into future steps)
        loss_fn: Loss function name
        metrics: List of metric names to compute
        negative_sampling_ratio: For link prediction tasks, the ratio of negative samples 
            to positive samples during training (default: 1.0 = equal positives and negatives)
    """
    name: str
    task_type: str
    target_node_type: Optional[str] = None
    target_edge_type: Optional[Tuple[str, str, str]] = None
    target_columns: List[str] = field(default_factory=list)
    horizons: List[int] = field(default_factory=lambda: [0])
    loss_fn: str = "mse"
    metrics: List[str] = field(default_factory=list)
    negative_sampling_ratio: float = 9.0
    # When True (node-prediction only), apply log1p(y) before loss + metrics.
    apply_log1p_to_target: bool = False


DEFAULT_LINK_PREDICTION_TASK = TaskDefinition(
    name="link_prediction",
    task_type=TASK_TYPE_LINK_PREDICTION,
    target_edge_type=("region", "has", "variant"),
    horizons=[0,1,2,3],
    loss_fn=LOSS_BCE_WITH_LOGITS,
    metrics=[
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

    ],
)

DEFAULT_REGION_PREDICTION_TASK = TaskDefinition(
    name="region_prediction",
    task_type=TASK_TYPE_NODE_PREDICTION,
    target_node_type="region",
    target_columns=["newly_infected_7d_sum_norm"],
    horizons=[0,1,2,3],
    loss_fn=LOSS_MSE,
    metrics=[METRIC_MSE, METRIC_MAE, METRIC_MALE],
)

DEFAULT_VARIANT_PREDICTION_TASK = TaskDefinition(
    name="variant_prediction",
    task_type=TASK_TYPE_NODE_PREDICTION,
    target_node_type="variant",
    target_columns=["proportion"],
    horizons=[0,1,2,3],
    loss_fn=LOSS_MSE,
    metrics=[METRIC_MSE, METRIC_MAE],
)

