"""
Node prediction task for predicting future node features.

This task handles prediction of:
- Region node features (e.g., newly_infected, hospitalized)
- Variant node features (e.g., proportion, prevalence)
"""

from typing import List, Optional
import torch
from torch_geometric.data import HeteroData

from .base_task import Task, TaskConfig
from ..config import TASK_TYPE_NODE_PREDICTION


class NodePredictionTask(Task):
    """
    Task for predicting future node features.
    
    Extracts targets from graph[node_type].y_future tensor which has shape
    [num_nodes, num_future_steps, num_features].
    
    The task can:
    - Predict all features or a subset (via target_columns)
    - Predict all horizons or a subset (via horizons)
    - Handle missing data via variant_exists mask (for variant nodes)
    
    Example:
        config = TaskConfig(
            name="region_infection_prediction",
            task_type="node_prediction",
            target_node_type="region",
            target_columns=["newly_infected", "hospitalized"],
            horizons=[0, 1, 2, 3],  # First 4 horizons
            loss_fn="mse",
            metrics=["mse", "mae", "male"],
        )
        task = NodePredictionTask(config)
    """
    
    def __init__(self, config: TaskConfig):
        """
        Initialize NodePredictionTask.
        
        Args:
            config: TaskConfig with task_type="node_prediction".
        
        Raises:
            ValueError: If config.task_type is not "node_prediction".
        """
        if config.task_type != TASK_TYPE_NODE_PREDICTION:
            raise ValueError(
                f"NodePredictionTask requires task_type='{TASK_TYPE_NODE_PREDICTION}', "
                f"got '{config.task_type}'"
            )
        super().__init__(config)
    
    @property
    def target_node_type(self) -> str:
        """Return the target node type."""
        return self.config.target_node_type
    
    def _get_feature_columns(self, graph: HeteroData) -> List[str]:
        """Get the feature column names for this node type."""
        if self.target_node_type == "region":
            return graph.region_feature_columns
        elif self.target_node_type == "variant":
            return graph.variant_feature_columns
        else:
            raise ValueError(f"Unknown node type: {self.target_node_type}")
    
    def _get_y_future(self, graph: HeteroData) -> torch.Tensor:
        """Get the y_future tensor for this node type."""
        return graph[self.target_node_type].y_future
    
    def get_targets(self, graph: HeteroData) -> torch.Tensor:
        """
        Extract target tensor from graph.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Target tensor with shape [num_nodes, len(horizons), len(target_columns)].
        """
        # [num_nodes, num_future_steps, num_features]
        y_future = self._get_y_future(graph)

        # -> [num_nodes, len(horizons), num_features]
        horizons = self.config.horizons
        targets = y_future[:, horizons, :]

        feature_columns = self._get_feature_columns(graph)
        if self._column_indices is None:
            self._column_indices = self._resolve_column_indices(graph, feature_columns)

        # -> [num_nodes, len(horizons), len(columns)]
        targets = targets[:, :, self._column_indices]

        if getattr(self.config, "apply_log1p_to_target", False):
            targets = torch.log1p(torch.clamp_min(targets, 0.0))

        return targets
    
    def get_mask(self, graph: HeteroData) -> Optional[torch.Tensor]:
        """
        Get validity mask for targets.
        
        For region nodes, all samples are typically valid (returns None).
        For variant nodes, uses variant_exists mask from future graphs.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Boolean mask tensor of shape [num_nodes], or None if all valid.
        """
        if self.target_node_type == "variant":
            if hasattr(graph[self.target_node_type], 'variant_exists'):
                return graph[self.target_node_type].variant_exists

        # Regions: all nodes valid.
        return None
    
    def get_output_dim(self, graph: HeteroData) -> int:
        """
        Get the output dimension for this task.
        
        Returns num_horizons * num_target_columns.
        
        Args:
            graph: Sample graph to infer dimensions from.
        
        Returns:
            Total number of outputs per node.
        """
        feature_columns = self._get_feature_columns(graph)
        if self._column_indices is None:
            self._column_indices = self._resolve_column_indices(graph, feature_columns)
        
        num_horizons = len(self.config.horizons)
        num_columns = len(self._column_indices)
        
        return num_horizons * num_columns
    
    def get_num_nodes(self, graph: HeteroData) -> int:
        """
        Get the number of nodes of this type in the graph.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Number of nodes.
        """
        return graph[self.target_node_type].num_nodes
    
    def reshape_predictions_to_targets(
        self,
        predictions: torch.Tensor,
        graph: HeteroData,
    ) -> torch.Tensor:
        """
        Reshape flat predictions to match target tensor shape.
        
        If model outputs [num_nodes, output_dim] and targets are 
        [num_nodes, num_horizons, num_columns], this reshapes predictions
        to match.
        
        Args:
            predictions: Model predictions with shape [num_nodes, output_dim].
            graph: Graph for getting dimensions.
        
        Returns:
            Reshaped predictions with shape [num_nodes, num_horizons, num_columns].
        """
        num_horizons = len(self.config.horizons)
        feature_columns = self._get_feature_columns(graph)
        if self._column_indices is None:
            self._column_indices = self._resolve_column_indices(graph, feature_columns)
        num_columns = len(self._column_indices)

        # [num_nodes, output_dim] -> [num_nodes, num_horizons, num_columns]
        return predictions.view(-1, num_horizons, num_columns)

