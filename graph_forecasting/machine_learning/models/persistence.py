"""
Persistence baseline model.

This module implements a simple baseline that predicts the current value
for all future horizons (i.e., assumes no change).
"""

from typing import Dict, List, Optional

import torch
import pytorch_lightning as pl
from torch_geometric.data import HeteroData

from ..tasks import Task
from ..config import (
    TASK_TYPE_NODE_PREDICTION,
    TASK_TYPE_LINK_PREDICTION,
    TASK_TYPE_EDGE_ATTRIBUTE,
)


class LastModel(pl.LightningModule):
    """
    Baseline model that predicts current values for all future horizons.
    
    This is a "naive" or "persistence" baseline that assumes the current
    state will persist unchanged into the future. No actual training is
    performed - the model simply copies current values to predictions.
    
    For each task type:
    - node_prediction: Uses current node features (x) for all horizons
    - link_prediction: Uses current edge existence for all horizons  
    - edge_attribute: Uses current edge features for all horizons
    
    Attributes:
        tasks: List of Task objects defining what to predict.
    
    Example:
        >>> model = LastModel(tasks=[node_task, link_task])
        >>> predictions = model(graph)
        >>> predictions["region_prediction"]  # Tensor of predictions
    """
    
    def __init__(self, tasks: List[Task]):
        """
        Initialize the persistence model.
        
        Args:
            tasks: List of Task objects defining prediction targets.
        """
        super().__init__()
        self.tasks = tasks
        self.is_trainable = False
        self._task_dict = {task.name: task for task in tasks}
    
    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Generate persistence predictions for all tasks.
        
        Args:
            data: HeteroData graph with current state and history.
        
        Returns:
            Dictionary mapping task names to prediction tensors.
            Tensor shapes match the target shapes for each task type.
        """
        predictions = {}
        
        for task in self.tasks:
            if task.task_type == TASK_TYPE_NODE_PREDICTION:
                predictions[task.name] = self._predict_node(data, task)
            elif task.task_type == TASK_TYPE_LINK_PREDICTION:
                predictions[task.name] = self._predict_link(data, task)
            elif task.task_type == TASK_TYPE_EDGE_ATTRIBUTE:
                predictions[task.name] = self._predict_edge_attr(data, task)
            else:
                raise ValueError(f"Unknown task type: {task.task_type}")
        
        return predictions
    
    def _predict_node(self, data: HeteroData, task: Task) -> torch.Tensor:
        """
        Generate persistence prediction for node features.
        
        Uses current node features (x) and broadcasts to all horizons.
        
        Args:
            data: HeteroData graph.
            task: NodePredictionTask instance.
        
        Returns:
            Tensor of shape [num_nodes, num_horizons, num_features].
        """
        node_type = task.config.target_node_type

        current_x = data[node_type].x  # [num_nodes, num_features]

        # targets: [num_nodes, num_horizons, num_columns]
        targets = task.get_targets(data)
        num_horizons = targets.shape[1]
        num_columns = targets.shape[2]

        if node_type == "region":
            feature_columns = data.region_feature_columns
        else:
            feature_columns = data.variant_feature_columns

        # Resolve which columns in current_x correspond to target columns.
        column_indices = task._column_indices
        if column_indices is None:
            # Fall back to all columns if not yet resolved.
            column_indices = list(range(min(current_x.shape[1], num_columns)))

        current_selected = current_x[:, column_indices]  # [num_nodes, num_columns]

        # Broadcast to all horizons: [num_nodes, num_horizons, num_columns]
        predictions = current_selected.unsqueeze(1).expand(-1, num_horizons, -1)
        
        return predictions.contiguous()
    
    def _predict_link(self, data: HeteroData, task: Task) -> torch.Tensor:
        """
        Generate persistence prediction for link existence.
        
        Uses the CURRENT edge existence from the graph's edge_index,
        NOT the last history step (which is t-1).
        
        Args:
            data: HeteroData graph.
            task: LinkPredictionTask instance.
        
        Returns:
            Tensor of shape [num_regions, num_variants, num_horizons].
        """
        # Current edge existence from edge_index, not history (history is strictly
        # before current time, so we need the actual current edges).
        edge_type = task.config.target_edge_type  # ("region", "has", "variant")
        edge_index = data[edge_type].edge_index

        num_regions = data["region"].num_nodes
        num_variants = data["variant"].num_nodes

        # Dense edge existence matrix from sparse edge_index.
        current_exists = torch.zeros(num_regions, num_variants, dtype=torch.bool, device=edge_index.device)
        if edge_index.numel() > 0:
            current_exists[edge_index[0], edge_index[1]] = True

        num_horizons = len(task.config.horizons)

        # Broadcast to all horizons: [num_regions, num_variants, num_horizons]
        predictions = current_exists.unsqueeze(-1).expand(-1, -1, num_horizons)
        
        return predictions.float().contiguous()
    
    def _predict_edge_attr(self, data: HeteroData, task: Task) -> torch.Tensor:
        """
        Generate persistence prediction for edge attributes.
        
        Uses the CURRENT edge features from the graph's edge_attr,
        NOT the last history step (which is t-1).
        
        Args:
            data: HeteroData graph.
            task: EdgeAttributePredictionTask instance.
        
        Returns:
            Tensor of shape [num_regions, num_variants, num_horizons, num_features].
        """
        # Current edge features from the graph, not history.
        edge_type = task.config.target_edge_type  # ("region", "has", "variant")
        edge_index = data[edge_type].edge_index
        edge_attr = data[edge_type].edge_attr if hasattr(data[edge_type], 'edge_attr') else None

        num_regions = data["region"].num_nodes
        num_variants = data["variant"].num_nodes

        # targets: [num_regions, num_variants, num_horizons, num_columns]
        targets = task.get_targets(data)
        num_horizons = targets.shape[2]
        num_columns = targets.shape[3]

        column_indices = task._column_indices
        if column_indices is None:
            if edge_attr is not None:
                column_indices = list(range(min(edge_attr.shape[1], num_columns)))
            else:
                column_indices = list(range(num_columns))
        
        # Dense edge features matrix from sparse representation.
        num_features = len(column_indices)
        current_features = torch.zeros(
            num_regions, num_variants, num_features,
            dtype=torch.float32,
            device=edge_index.device if edge_index.numel() > 0 else 'cpu'
        )

        if edge_attr is not None and edge_index.numel() > 0:
            selected_features = edge_attr[:, column_indices]
            current_features[edge_index[0], edge_index[1]] = selected_features
        
        # Broadcast to all horizons: [num_regions, num_variants, num_horizons, num_features]
        predictions = current_features.unsqueeze(2).expand(-1, -1, num_horizons, -1)
        
        return predictions.contiguous()
    
    def predict_step(
        self,
        batch: HeteroData,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """
        PyTorch Lightning predict step.
        
        Args:
            batch: HeteroData graph batch.
            batch_idx: Index of current batch.
            dataloader_idx: Index of current dataloader.
        
        Returns:
            Dictionary of predictions for all tasks.
        """
        return self(batch)
    
    def configure_optimizers(self):
        """
        Configure optimizers (not needed for persistence model).
        
        Returns None since no training is performed.
        """
        return None
    
    def training_step(self, batch, batch_idx):
        """
        Training step (not needed for persistence model).
        
        Raises NotImplementedError since this model doesn't train.
        """
        raise NotImplementedError(
            "LastModel does not support training. "
            "It is a baseline that uses current values as predictions."
        )

