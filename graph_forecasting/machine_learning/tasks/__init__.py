"""
Task abstractions for different prediction types.

Task types:
- NodePredictionTask: Predict future node features (region or variant)
- LinkPredictionTask: Predict future edge existence (region-variant)
- EdgeAttributePredictionTask: Predict future edge attributes
"""

from .base_task import Task, TaskConfig
from .node_prediction import NodePredictionTask
from .link_prediction import LinkPredictionTask
from .edge_attribute import EdgeAttributePredictionTask
from .task_registry import create_task, create_tasks, TASK_REGISTRY

# Re-export task type constants for convenience
from ..config import (
    TASK_TYPE_NODE_PREDICTION,
    TASK_TYPE_LINK_PREDICTION,
    TASK_TYPE_EDGE_ATTRIBUTE,
)

__all__ = [
    "Task",
    "TaskConfig",
    "NodePredictionTask",
    "LinkPredictionTask",
    "EdgeAttributePredictionTask",
    "create_task",
    "create_tasks",
    "TASK_REGISTRY",
    # Task type constants
    "TASK_TYPE_NODE_PREDICTION",
    "TASK_TYPE_LINK_PREDICTION",
    "TASK_TYPE_EDGE_ATTRIBUTE",
]

