"""
Edge attribute prediction task for predicting future edge features.

This task handles prediction of edge attributes (e.g., proportion, prevalence)
for region-variant edges in the COVID-19 prediction context.
"""

from typing import List, Optional
import torch
from torch_geometric.data import HeteroData

from .base_task import Task, TaskConfig
from ..config import TASK_TYPE_EDGE_ATTRIBUTE


class EdgeAttributePredictionTask(Task):
    """
    Task for predicting future edge attributes.
    
    Extracts targets from graph.region_variant_edge_features_future which has
    shape [num_regions, num_variants, num_future_steps, num_features].
    
    The task predicts continuous edge features (e.g., proportion, prevalence)
    for each (region, variant, horizon) combination.
    
    Example:
        config = TaskConfig(
            name="variant_proportion_prediction",
            task_type="edge_attribute",
            target_edge_type=("region", "has", "variant"),
            target_columns=["proportion", "prevalence"],
            horizons=[0, 1, 2, 3],  # First 4 horizons
            loss_fn="mse",
            metrics=["mse", "mae", "male"],
        )
        task = EdgeAttributePredictionTask(config)
    """
    
    def __init__(self, config: TaskConfig):
        """
        Initialize EdgeAttributePredictionTask.
        
        Args:
            config: TaskConfig with task_type="edge_attribute".
        
        Raises:
            ValueError: If config.task_type is not "edge_attribute".
        """
        if config.task_type != TASK_TYPE_EDGE_ATTRIBUTE:
            raise ValueError(
                f"EdgeAttributePredictionTask requires task_type='{TASK_TYPE_EDGE_ATTRIBUTE}', "
                f"got '{config.task_type}'"
            )
        super().__init__(config)
    
    @property
    def target_edge_type(self) -> tuple:
        """Return the target edge type tuple."""
        return self.config.target_edge_type
    
    def _get_feature_columns(self, graph: HeteroData) -> List[str]:
        """Get the edge feature column names."""
        return graph.region_variant_edge_feature_columns
    
    def get_targets(self, graph: HeteroData) -> torch.Tensor:
        """
        Extract target tensor for edge attributes.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Target tensor with shape 
            [num_regions, num_variants, len(horizons), len(target_columns)].
        """
        # [num_regions, num_variants, num_future_steps, num_features]
        edge_features = graph.region_variant_edge_features_future

        horizons = self.config.horizons
        targets = edge_features[:, :, horizons, :]

        feature_columns = self._get_feature_columns(graph)
        if self._column_indices is None:
            self._column_indices = self._resolve_column_indices(graph, feature_columns)

        targets = targets[:, :, :, self._column_indices]

        return targets
    
    def get_mask(self, graph: HeteroData) -> Optional[torch.Tensor]:
        """
        Get validity mask for targets.
        
        For edge attribute prediction, we should only compute loss/metrics
        on edges that exist. Uses region_variant_edge_exists_future.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Boolean mask tensor of shape [num_regions, num_variants, len(horizons)].
        """
        edge_exists = graph.region_variant_edge_exists_future
        horizons = self.config.horizons
        return edge_exists[:, :, horizons]
    
    def get_output_dim(self, graph: HeteroData) -> int:
        """
        Get the output dimension for this task.
        
        For edge attribute prediction, output is num_horizons * num_target_columns
        per region-variant pair.
        
        Args:
            graph: Sample graph to infer dimensions from.
        
        Returns:
            Number of outputs per region-variant pair.
        """
        feature_columns = self._get_feature_columns(graph)
        if self._column_indices is None:
            self._column_indices = self._resolve_column_indices(graph, feature_columns)
        
        num_horizons = len(self.config.horizons)
        num_columns = len(self._column_indices)
        
        return num_horizons * num_columns
    
    def get_num_regions(self, graph: HeteroData) -> int:
        """Get number of region nodes."""
        return graph["region"].num_nodes
    
    def get_num_variants(self, graph: HeteroData) -> int:
        """Get number of variant nodes."""
        return graph["variant"].num_nodes
    
    def reshape_predictions_to_targets(
        self,
        predictions: torch.Tensor,
        graph: HeteroData,
    ) -> torch.Tensor:
        """
        Reshape flat predictions to match target tensor shape.
        
        Args:
            predictions: Model predictions.
            graph: Graph for getting dimensions.
        
        Returns:
            Reshaped predictions with shape 
            [num_regions, num_variants, num_horizons, num_columns].
        """
        num_regions = self.get_num_regions(graph)
        num_variants = self.get_num_variants(graph)
        num_horizons = len(self.config.horizons)
        feature_columns = self._get_feature_columns(graph)
        if self._column_indices is None:
            self._column_indices = self._resolve_column_indices(graph, feature_columns)
        num_columns = len(self._column_indices)
        
        return predictions.view(num_regions, num_variants, num_horizons, num_columns)
    
    def get_current_edge_features(self, graph: HeteroData) -> torch.Tensor:
        """
        Get the current edge features matrix.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Tensor of shape [num_regions, num_variants, num_features] with
            current edge features (0 for non-existent edges).
        """
        edge_type = self.target_edge_type
        if edge_type not in graph.edge_types:
            num_features = len(self._get_feature_columns(graph))
            return torch.zeros(
                self.get_num_regions(graph),
                self.get_num_variants(graph),
                num_features,
            )
        
        edge_index = graph[edge_type].edge_index
        edge_attr = graph[edge_type].edge_attr if hasattr(graph[edge_type], 'edge_attr') else None
        
        num_regions = self.get_num_regions(graph)
        num_variants = self.get_num_variants(graph)
        num_features = edge_attr.shape[1] if edge_attr is not None else 0

        features = torch.zeros(num_regions, num_variants, num_features)
        if edge_attr is not None and edge_index.numel() > 0:
            features[edge_index[0], edge_index[1]] = edge_attr
        
        return features

