"""
Task registry for creating tasks by type.

This module provides a factory function to create tasks from TaskConfig objects,
enabling config-driven task selection.
"""

from typing import Dict, Type, List

from .base_task import Task, TaskConfig
from .node_prediction import NodePredictionTask
from .link_prediction import LinkPredictionTask
from .edge_attribute import EdgeAttributePredictionTask
from ..config import (
    TASK_TYPE_NODE_PREDICTION,
    TASK_TYPE_LINK_PREDICTION,
    TASK_TYPE_EDGE_ATTRIBUTE,
)


# Registry mapping task types to their classes
TASK_REGISTRY: Dict[str, Type[Task]] = {
    TASK_TYPE_NODE_PREDICTION: NodePredictionTask,
    TASK_TYPE_LINK_PREDICTION: LinkPredictionTask,
    TASK_TYPE_EDGE_ATTRIBUTE: EdgeAttributePredictionTask,
}


def create_task(config: TaskConfig) -> Task:
    """
    Create a task instance from a TaskConfig.
    
    Args:
        config: TaskConfig specifying the task parameters.
    
    Returns:
        Task instance of the appropriate type.
    
    Raises:
        ValueError: If the task type is not registered.
    
    Example:
        >>> config = TaskConfig(
        ...     name="region_prediction",
        ...     task_type="node_prediction",
        ...     target_node_type="region",
        ...     horizons=[0, 1, 2],
        ...     metrics=["mse", "mae"],
        ... )
        >>> task = create_task(config)
    """
    task_type = config.task_type
    
    if task_type not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise ValueError(
            f"Unknown task type: '{task_type}'. Available types: {available}"
        )
    
    task_class = TASK_REGISTRY[task_type]
    return task_class(config)


def create_tasks(configs: List[TaskConfig]) -> List[Task]:
    """
    Create multiple task instances from a list of TaskConfigs.
    
    Args:
        configs: List of TaskConfig objects.
    
    Returns:
        List of Task instances.
    
    Example:
        >>> configs = [
        ...     TaskConfig(name="task1", task_type="node_prediction", ...),
        ...     TaskConfig(name="task2", task_type="link_prediction", ...),
        ... ]
        >>> tasks = create_tasks(configs)
    """
    return [create_task(config) for config in configs]


def register_task(task_type: str, task_class: Type[Task]) -> None:
    """
    Register a custom task class.
    
    Args:
        task_type: Type identifier for the task.
        task_class: Task class to register.
    
    Example:
        >>> class MyCustomTask(Task):
        ...     ...
        >>> register_task("my_custom", MyCustomTask)
    """
    TASK_REGISTRY[task_type] = task_class


def list_available_task_types() -> List[str]:
    """
    List all available task types.
    
    Returns:
        Sorted list of registered task type names.
    """
    return sorted(TASK_REGISTRY.keys())

