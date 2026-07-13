"""
Base task abstraction for prediction tasks.

This module defines:
- TaskConfig: Configuration dataclass for task definition
- Task: Abstract base class for all prediction tasks
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from ..config import (
    TASK_TYPE_NODE_PREDICTION,
    TASK_TYPE_LINK_PREDICTION,
    TASK_TYPE_EDGE_ATTRIBUTE,
    LOSS_MSE,
    LOSS_MAE,
    LOSS_BCE,
    LOSS_BCE_WITH_LOGITS,
    LOSS_BCE_WITH_LOGITS_SPREAD,
)
from ..metrics import create_metrics, Metric


@dataclass
class TaskConfig:
    """
    Configuration for a prediction task.
    
    Attributes:
        name: Unique name for this task (e.g., "region_infection_prediction").
        task_type: Type of task - one of:
            - "node_prediction": Predict future node features
            - "link_prediction": Predict future edge existence
            - "edge_attribute": Predict future edge attributes
        target_node_type: For node prediction, which node type to predict
            ("region" or "variant"). Required for node_prediction tasks.
        target_edge_type: For link/edge tasks, the edge type tuple
            (e.g., ("region", "has", "variant")). Required for link/edge tasks.
        target_columns: List of column names to predict. For node prediction,
            these should match columns in y_future. For edge attribute prediction,
            these should match columns in region_variant_edge_features_future.
            Empty list means predict all columns.
        horizons: List of horizon indices to predict (0-7 for weekly graphs).
            These index into the temporal dimension of y_future or edge_features_future.
        loss_fn: Loss function name ("mse", "mae", "bce", "bce_with_logits", "bce_with_logits_spread").
        metrics: List of metric names for evaluation (e.g., ["mse", "mae"]).
        negative_sampling_ratio: For link prediction tasks, the ratio of negative samples
            to positive samples during training (default: 9.0 = 9 negatives per positive).
    """
    name: str
    task_type: str
    target_node_type: Optional[str] = None
    target_edge_type: Optional[Tuple[str, str, str]] = None
    target_columns: List[str] = field(default_factory=list)
    horizons: List[int] = field(default_factory=lambda: [0])
    loss_fn: str = LOSS_MSE
    metrics: List[str] = field(default_factory=lambda: ["mse", "mae"])
    negative_sampling_ratio: float = 9.0
    # When True (node-prediction only), apply log1p(y) before loss + metrics.
    # Predictions are then trained and reported in log space.
    apply_log1p_to_target: bool = False

    def __post_init__(self):
        """Validate configuration."""
        valid_task_types = {
            TASK_TYPE_NODE_PREDICTION,
            TASK_TYPE_LINK_PREDICTION,
            TASK_TYPE_EDGE_ATTRIBUTE,
        }
        if self.task_type not in valid_task_types:
            raise ValueError(
                f"Invalid task_type: '{self.task_type}'. "
                f"Must be one of: {valid_task_types}"
            )
        
        if self.task_type == TASK_TYPE_NODE_PREDICTION:
            if self.target_node_type is None:
                raise ValueError(
                    "target_node_type is required for node_prediction tasks"
                )
        
        if self.task_type in {TASK_TYPE_LINK_PREDICTION, TASK_TYPE_EDGE_ATTRIBUTE}:
            if self.target_edge_type is None:
                raise ValueError(
                    f"target_edge_type is required for {self.task_type} tasks"
                )
        
        valid_losses = {LOSS_MSE, LOSS_MAE, LOSS_BCE, LOSS_BCE_WITH_LOGITS, LOSS_BCE_WITH_LOGITS_SPREAD}
        if self.loss_fn not in valid_losses:
            raise ValueError(
                f"Invalid loss_fn: '{self.loss_fn}'. "
                f"Must be one of: {valid_losses}"
            )


class Task(ABC):
    """
    Abstract base class for prediction tasks.
    
    A Task defines:
    - What to predict (targets)
    - How to compute loss
    - Which metrics to track
    - How to extract data from graph objects
    
    Subclasses implement specific logic for:
    - Node prediction (region/variant features)
    - Link prediction (edge existence)
    - Edge attribute prediction (edge features)
    """
    
    def __init__(self, config: TaskConfig):
        """
        Initialize the task.

        Args:
            config: TaskConfig with task parameters.
        """
        self.config = config
        self._metrics: Optional[List[Metric]] = None
        self._column_indices: Optional[List[int]] = None

    @property
    def name(self) -> str:
        """Return task name."""
        return self.config.name
    
    @property
    def task_type(self) -> str:
        """Return task type."""
        return self.config.task_type
    
    @property
    def horizons(self) -> List[int]:
        """Return prediction horizons."""
        return self.config.horizons
    
    def get_metrics(self) -> List[Metric]:
        """
        Get metric instances for this task.
        
        Returns:
            List of Metric instances.
        """
        if self._metrics is None:
            # Link-prediction models emit raw logits (no sigmoid), so classification
            # metrics must binarise at logit 0.0 (== prob 0.5).
            if self.task_type == TASK_TYPE_LINK_PREDICTION:
                self._metrics = create_metrics(self.config.metrics, threshold=0.0)
            else:
                self._metrics = create_metrics(self.config.metrics)
        return self._metrics
    
    def reset_metrics(self) -> None:
        """Reset all metrics to initial state."""
        for metric in self.get_metrics():
            metric.reset()
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute all metrics and return results.
        
        Returns:
            Dictionary mapping "{task_name}/{metric_name}" to metric value.
        """
        results = {}
        for metric in self.get_metrics():
            metric_results = metric.compute()
            for key, value in metric_results.items():
                results[f"{self.name}/{key}"] = value
        return results
    
    @abstractmethod
    def get_targets(self, graph: HeteroData) -> torch.Tensor:
        """
        Extract target tensor from graph.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Target tensor with shape depending on task type.
        """
        pass
    
    @abstractmethod
    def get_mask(self, graph: HeteroData) -> Optional[torch.Tensor]:
        """
        Get validity mask for targets.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Boolean mask tensor, or None if all samples are valid.
            Shape should broadcast with targets.
        """
        pass
    
    @abstractmethod
    def get_output_dim(self, graph: HeteroData) -> int:
        """
        Get the output dimension for this task.
        
        This is used for constructing the model's output layer.
        
        Args:
            graph: Sample graph to infer dimensions from.
        
        Returns:
            Number of output features per sample.
        """
        pass
    
    def _resolve_column_indices(
        self,
        graph: HeteroData,
        available_columns: List[str],
    ) -> List[int]:
        """
        Resolve target column names to indices.
        
        Args:
            graph: Graph object (for accessing column lists).
            available_columns: List of available column names.
        
        Returns:
            List of column indices.
        """
        if not self.config.target_columns:
            # Empty list means all columns
            return list(range(len(available_columns)))
        
        indices = []
        for col in self.config.target_columns:
            if col not in available_columns:
                raise ValueError(
                    f"Target column '{col}' not found. "
                    f"Available columns: {available_columns}"
                )
            indices.append(available_columns.index(col))
        return indices
    
    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        graph: Optional[HeteroData] = None,
    ) -> torch.Tensor:
        """
        Compute loss for this task.
        
        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            mask: Optional validity mask.
            graph: Optional graph object (required for spread loss).
        
        Returns:
            Scalar loss tensor.
        """
        if mask is not None:
            mask = mask.bool()
            predictions = predictions[mask]
            targets = targets[mask]

        if predictions.numel() == 0:
            return torch.tensor(0.0, device=predictions.device)

        if self.config.loss_fn == LOSS_MSE:
            return F.mse_loss(predictions, targets)
        elif self.config.loss_fn == LOSS_MAE:
            return F.l1_loss(predictions, targets)
        elif self.config.loss_fn == LOSS_BCE:
            return F.binary_cross_entropy(predictions, targets)
        elif self.config.loss_fn == LOSS_BCE_WITH_LOGITS:
            # Balance rare positive class; pos_weight = num_neg / num_pos
            num_pos = targets.sum()
            num_neg = targets.numel() - num_pos
            if num_pos > 0:
                pos_weight = torch.clamp(num_neg / num_pos, min=1.0)
            else:
                pos_weight = torch.tensor(1.0, device=predictions.device)
            return F.binary_cross_entropy_with_logits(predictions, targets, pos_weight=pos_weight)
        elif self.config.loss_fn == LOSS_BCE_WITH_LOGITS_SPREAD:
            # Score loss only on currently-negative edges, focusing the model on
            # predicting which new edges will appear.
            if graph is None:
                raise ValueError("LOSS_BCE_WITH_LOGITS_SPREAD requires graph parameter")

            if not hasattr(self, 'get_first_time_edge_mask'):
                raise ValueError(
                    "LOSS_BCE_WITH_LOGITS_SPREAD only works with LinkPredictionTask"
                )

            # [num_regions, num_variants]; broadcast over the horizon dimension.
            first_time_mask = self.get_first_time_edge_mask(graph)
            first_time_mask = first_time_mask.unsqueeze(-1).expand_as(predictions)

            spread_predictions = predictions[first_time_mask]
            spread_targets = targets[first_time_mask]

            if spread_predictions.numel() == 0:
                return torch.tensor(0.0, device=predictions.device)

            return F.binary_cross_entropy_with_logits(spread_predictions, spread_targets)
        else:
            raise ValueError(f"Unknown loss function: {self.config.loss_fn}")
    
    def update_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Update all metrics with a batch of predictions.

        Args:
            predictions: Model predictions.
            targets: Ground truth targets.
            mask: Optional validity mask.
            **kwargs: Additional masks passed to metrics (e.g., edge_mask, first_time_mask).
                      Each metric uses the kwargs it needs.
        """
        for metric in self.get_metrics():
            metric.update(predictions, targets, mask, **kwargs)
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name='{self.name}', "
            f"type='{self.task_type}', "
            f"horizons={self.horizons})"
        )

