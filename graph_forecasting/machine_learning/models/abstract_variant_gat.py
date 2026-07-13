"""
Abstract parent class for VariantGAT-family models (heterogeneous, multi-task).

Provides shared logic for VariantGAT and VariantGAT_LSTM: feature extraction with
optional Z-score normalization, per-task decoder construction, multi-task loss
aggregation, and Lightning training/validation hooks. Concrete subclasses must
implement forward().
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .abstract_gnn_model import AbstractGNNModel
from .components import (
    NodeDecoder,
    LinkPredictionDecoder,
    DotProductLinkDecoder,
    EdgeAttributeDecoder,
    VARIANT_TO_REGION_EDGE,
    REGION_TO_VARIANT_EDGE,
    add_persistence_anchor,
)
from ..tasks import Task
from ..config import (
    TASK_TYPE_NODE_PREDICTION,
    TASK_TYPE_LINK_PREDICTION,
    TASK_TYPE_EDGE_ATTRIBUTE,
)
from ..training.trainer import TrainingConfig


class AbstractVariantGAT(AbstractGNNModel):
    """
    Abstract parent class for VariantGAT-family models.
    
    Contains shared logic for:
    - Task management and decoder creation
    - Feature extraction from graphs
    - Loss computation
    - Training and validation steps
    
    Subclasses must implement the forward() method to define
    how the model processes input graphs.
    """
    
    def __init__(
        self,
        tasks: List[Task],
        region_input_indices: List[int],
        variant_input_indices: List[int],
        edge_input_indices: List[int],
        training_config: TrainingConfig,
        hidden_dim: int = 64,
        concat_original_features: bool = True,
        region_edge_types: List[str] = None,
        link_decoder_type: str = "mlp",
        dropout: float = 0.0,
        residual_head: bool = False,
    ):
        """
        Args:
            tasks: List of Task objects defining prediction targets.
            region_input_indices: Indices of region features to use as input.
            variant_input_indices: Indices of variant features to use as input.
            edge_input_indices: Indices of edge features to use.
            training_config: Training configuration including learning rate and scheduler params.
            hidden_dim: Hidden dimension for encoder and decoders.
            concat_original_features: Whether to concatenate original features in decoders.
            region_edge_types: Which region-region edge types to use (default: ['mobility']).
            link_decoder_type: Type of link prediction decoder ('mlp' or 'dot_product').
            dropout: Dropout probability for regularization.
            residual_head: If True, node-prediction decoder output is treated as a delta
                on the most recent observed value rather than the absolute prediction.
        """
        super().__init__()
        
        self.tasks = tasks
        self.task_dict = {task.name: task for task in tasks}
        self.region_input_indices = region_input_indices
        self.variant_input_indices = variant_input_indices
        self.edge_input_indices = edge_input_indices
        self.hidden_dim = hidden_dim
        self.concat_original_features = concat_original_features
        self.region_edge_types = region_edge_types or ['mobility']
        self.training_config = training_config
        self.link_decoder_type = link_decoder_type
        self.dropout = dropout
        self.residual_head = residual_head

        self.region_input_dim = len(region_input_indices)
        self.variant_input_dim = len(variant_input_indices)
        self.edge_input_dim = len(edge_input_indices) if edge_input_indices else 1

        # Filled in by subclasses calling _create_decoders().
        self.decoders = nn.ModuleDict()

        # Normalization buffers (initialized to identity, will be set before training)
        self.register_buffer("region_mean", torch.zeros(self.region_input_dim))
        self.register_buffer("region_std", torch.ones(self.region_input_dim))
        self.register_buffer("variant_mean", torch.zeros(self.variant_input_dim))
        self.register_buffer("variant_std", torch.ones(self.variant_input_dim))
        # Region<->variant edge-feature normalization (z-score). Sized to the
        # sliced edge-feature count; identity until set_normalization_stats().
        self.register_buffer("variant_edge_mean", torch.zeros(self.edge_input_dim))
        self.register_buffer("variant_edge_std", torch.ones(self.edge_input_dim))

    def set_normalization_stats(self, stats: Dict[str, torch.Tensor]) -> None:
        """
        Set normalization statistics from a dictionary.

        Args:
            stats: Dictionary containing 'region_mean', 'region_std',
                   'variant_mean', and 'variant_std' tensors. May optionally
                   contain 'variant_edge_mean' / 'variant_edge_std' for the
                   region<->variant edge features.
        """
        self.region_mean.copy_(stats["region_mean"])
        self.region_std.copy_(stats["region_std"])
        self.variant_mean.copy_(stats["variant_mean"])
        self.variant_std.copy_(stats["variant_std"])
        # Edge-feature stats are optional (only present when edge features are used)
        if "variant_edge_mean" in stats and "variant_edge_std" in stats:
            self.variant_edge_mean.copy_(stats["variant_edge_mean"])
            self.variant_edge_std.copy_(stats["variant_edge_std"])
    
    def _create_decoders(
        self,
        region_embedding_dim: Optional[int] = None,
        variant_embedding_dim: Optional[int] = None,
    ):
        """Create task-specific decoders based on task types.

        Args:
            region_embedding_dim: Width of the region embedding each region
                `NodeDecoder` will consume. Defaults to `self.hidden_dim`
                (snapshot models / LSTM models that keep an fc1 projection).
            variant_embedding_dim: Width of the variant embedding each variant
                `NodeDecoder` will consume. Defaults to `self.hidden_dim`.

        Note: pair decoders (LinkPredictionDecoder, EdgeAttributeDecoder,
        DotProductLinkDecoder) still assume both streams share `hidden_dim`
        — the dot product / shared MLP structure requires it. LSTM-family
        subclasses that want to keep pair decoders must keep an fc1 that
        projects both streams back to `hidden_dim` before this method runs.
        """
        for task in self.tasks:
            num_horizons = len(task.config.horizons)

            if task.task_type == TASK_TYPE_NODE_PREDICTION:
                target_node_type = task.config.target_node_type
                num_features = len(task.config.target_columns) if task.config.target_columns else 1

                if target_node_type == "region":
                    node_input_dim = self.region_input_dim
                    emb_dim = region_embedding_dim
                elif target_node_type == "variant":
                    node_input_dim = self.variant_input_dim
                    emb_dim = variant_embedding_dim
                else:
                    raise ValueError(f"Unknown target_node_type: {target_node_type}")

                self.decoders[task.name] = NodeDecoder(
                    hidden_dim=self.hidden_dim,
                    node_input_dim=node_input_dim,
                    num_horizons=num_horizons,
                    num_output_features=num_features,
                    embedding_dim=emb_dim,
                    concat_original_features=self.concat_original_features,
                    only_positive_outputs=False,
                    dropout=self.dropout,
                )

            elif task.task_type == TASK_TYPE_LINK_PREDICTION:
                if self.link_decoder_type == "dot_product":
                    self.decoders[task.name] = DotProductLinkDecoder(
                        hidden_dim=self.hidden_dim,
                        num_horizons=num_horizons,
                        use_scaling=True,
                    )
                elif self.link_decoder_type == "mlp":
                    self.decoders[task.name] = LinkPredictionDecoder(
                        hidden_dim=self.hidden_dim,
                        region_input_dim=self.region_input_dim,
                        variant_input_dim=self.variant_input_dim,
                        num_horizons=num_horizons,
                        concat_original_features=self.concat_original_features,
                        dropout=self.dropout,
                    )
                else:
                    raise ValueError(f"Unknown link_decoder_type: {self.link_decoder_type}. Must be 'mlp' or 'dot_product'.")

            elif task.task_type == TASK_TYPE_EDGE_ATTRIBUTE:
                num_features = len(task.config.target_columns) if task.config.target_columns else 1
                self.decoders[task.name] = EdgeAttributeDecoder(
                    hidden_dim=self.hidden_dim,
                    region_input_dim=self.region_input_dim,
                    variant_input_dim=self.variant_input_dim,
                    num_horizons=num_horizons,
                    num_output_features=num_features,
                    concat_original_features=self.concat_original_features,
                    dropout=self.dropout,
                )
            
            else:
                raise ValueError(f"Unknown task type: {task.task_type}")
    
    def _extract_features(
        self, 
        graph: HeteroData,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict, Dict]:
        """
        Extract features from graph using configured indices.
        
        Returns:
            (region_features, variant_features, edge_index_dict, edge_attr_dict)
        """
        device = next(self.parameters()).device

        region_features = graph["region"].x[:, self.region_input_indices].to(device)
        variant_features = graph["variant"].x[:, self.variant_input_indices].to(device)

        # Z-score normalization: (x - mean) / (std + eps).
        region_features = (region_features - self.region_mean) / (self.region_std + 1e-8)
        variant_features = (variant_features - self.variant_mean) / (self.variant_std + 1e-8)

        # Fail fast on NaN/Inf to surface data issues early.
        assert not torch.isnan(region_features).any(), \
            f"NaN values found in region features. Check region_input_indices: {self.region_input_indices}"
        assert not torch.isinf(region_features).any(), \
            f"Inf values found in region features. Check region_input_indices: {self.region_input_indices}"
        assert not torch.isnan(variant_features).any(), \
            f"NaN values found in variant features. Check variant_input_indices: {self.variant_input_indices}"
        assert not torch.isinf(variant_features).any(), \
            f"Inf values found in variant features. Check variant_input_indices: {self.variant_input_indices}"
        
        edge_index_dict = {}
        edge_attr_dict = {}

        for edge_type in graph.edge_types:
            edge_index = graph[edge_type].edge_index.to(device)
            edge_index_dict[edge_type] = edge_index

            if hasattr(graph[edge_type], 'edge_attr') and graph[edge_type].edge_attr is not None:
                edge_attr = graph[edge_type].edge_attr.to(device)

                if edge_type in (REGION_TO_VARIANT_EDGE, VARIANT_TO_REGION_EDGE):
                    if self.edge_input_indices and edge_attr.dim() == 2:
                        edge_attr = edge_attr[:, self.edge_input_indices]
                        # Z-score the region<->variant edge features. Raw, they mix
                        # counts up to ~1e3 with 0..1 proportions/logits, so the
                        # high-magnitude columns dominate the GAT attention and the
                        # link/edge decoders. Stats are fit on the training graphs.
                        edge_attr = (edge_attr - self.variant_edge_mean) / (self.variant_edge_std + 1e-8)
                elif edge_type[0] == "region" and edge_type[-1] == "region":
                    # GCN/attention over region<->region edges; keep non-negative.
                    edge_attr = edge_attr.clamp_min(0)

                assert not torch.isnan(edge_attr).any(), \
                    f"NaN values found in edge attributes for {edge_type}"
                assert not torch.isinf(edge_attr).any(), \
                    f"Inf values found in edge attributes for {edge_type}"
                
                edge_attr_dict[edge_type] = edge_attr
        
        return region_features, variant_features, edge_index_dict, edge_attr_dict
    
    def _get_current_edge_matrix(
        self,
        graph: HeteroData,
        num_regions: int,
        num_variants: int,
    ) -> torch.Tensor:
        """
        Extract current edge existence as a binary matrix.
        
        Args:
            graph: HeteroData graph object.
            num_regions: Number of region nodes.
            num_variants: Number of variant nodes.
            
        Returns:
            Binary tensor of shape [num_regions, num_variants] where 1 indicates
            an edge exists at the current timestep, 0 otherwise.
        """
        device = next(self.parameters()).device
        edge_matrix = torch.zeros(num_regions, num_variants, device=device)

        edge_type = REGION_TO_VARIANT_EDGE
        if edge_type in graph.edge_types:
            edge_index = graph[edge_type].edge_index.to(device)
            if edge_index.numel() > 0:
                edge_matrix[edge_index[0], edge_index[1]] = 1.0
        
        return edge_matrix
    
    def _decode_tasks(
        self,
        region_emb: torch.Tensor,
        variant_emb: torch.Tensor,
        original_region_features: torch.Tensor,
        original_variant_features: torch.Tensor,
        current_edge_matrix: torch.Tensor,
        graph: HeteroData,
    ) -> Dict[str, torch.Tensor]:
        """
        Dispatch each task to its decoder. Shared by snapshot and LSTM variants.

        Args:
            region_emb: Final region embeddings [num_regions, hidden_dim].
            variant_emb: Final variant embeddings [num_variants, hidden_dim].
            original_region_features: Raw region features (last snapshot for LSTM)
                used by decoders when concat_original_features is True.
            original_variant_features: Raw variant features (last snapshot for LSTM).
            current_edge_matrix: Binary [num_regions, num_variants] edge existence
                matrix from the current (or last historical) graph; consumed by the
                link/edge decoders.

        Returns:
            Dict mapping task names to prediction tensors.
        """
        orig_region = original_region_features if self.concat_original_features else None
        orig_variant = original_variant_features if self.concat_original_features else None

        predictions: Dict[str, torch.Tensor] = {}
        for task in self.tasks:
            decoder = self.decoders[task.name]

            if task.task_type == TASK_TYPE_NODE_PREDICTION:
                # Region or variant node prediction — pick the right embedding/features.
                if task.config.target_node_type == "region":
                    predictions[task.name] = decoder(region_emb, orig_region)
                else:
                    predictions[task.name] = decoder(variant_emb, orig_variant)
                # Residual head: prediction = current_value + delta (persistence default).
                if self.residual_head:
                    predictions[task.name] = add_persistence_anchor(predictions[task.name], graph, task)

            elif task.task_type in {TASK_TYPE_LINK_PREDICTION, TASK_TYPE_EDGE_ATTRIBUTE}:
                # Pair-wise prediction over all (region, variant) pairs.
                predictions[task.name] = decoder(
                    region_emb, variant_emb, orig_region, orig_variant, current_edge_matrix
                )

            else:
                raise ValueError(f"Unknown task type: {task.task_type}")

        return predictions

    # forward() is declared abstract on AbstractGNNModel.
    # _compute_loss, on_validation_epoch_end, and predict_step also live there.

    def training_step(self, batch: HeteroData, batch_idx: int) -> torch.Tensor:
        """
        Training step: compute loss for batch.
        
        Args:
            batch: HeteroData graph (with or without history_graphs attribute).
        """
        # Set all link prediction tasks to training mode (enables negative sampling)
        for task in self.tasks:
            if task.task_type == TASK_TYPE_LINK_PREDICTION:
                task.set_training_mode(True)
        
        predictions = self(batch)
        total_loss, per_task_losses = self._compute_loss(predictions, batch)

        self.log('train_loss', total_loss, prog_bar=True, batch_size=1)
        for task_name, loss in per_task_losses.items():
            self.log(f'train_loss/{task_name}', loss, batch_size=1)

        # Lightning accumulates gradients by summing across `accumulate_grad_batches`
        # steps before stepping the optimizer. Scale the returned loss so the
        # accumulated gradient is the mean per-graph gradient, not the sum.
        accum = self.trainer.accumulate_grad_batches if self.trainer is not None else 1
        return total_loss / accum

    def on_validation_epoch_start(self):
        """Reset metrics at the start of validation epoch."""
        for task in self.tasks:
            task.reset_metrics()
            # Set link prediction tasks to validation mode (disables negative sampling)
            if task.task_type == TASK_TYPE_LINK_PREDICTION:
                task.set_training_mode(False)
    
    def validation_step(self, batch: HeteroData, batch_idx: int) -> torch.Tensor:
        """
        Validation step: compute loss and update metrics for batch.
        
        Args:
            batch: HeteroData graph (with or without history_graphs attribute).
        """
        predictions = self(batch)
        total_loss, per_task_losses = self._compute_loss(predictions, batch)

        self.log('val_loss', total_loss, prog_bar=True, batch_size=1)
        for task_name, loss in per_task_losses.items():
            self.log(f'val_loss/{task_name}', loss, batch_size=1)

        for task in self.tasks:
            pred = predictions[task.name]
            target = task.get_targets(batch).to(self.device)
            mask = task.get_mask(batch)
            if mask is not None:
                mask = mask.to(self.device)

            first_time_mask = None
            if task.task_type == TASK_TYPE_LINK_PREDICTION:
                first_time_mask = task.get_first_time_edge_mask(batch)
                # Expand to match target shape [num_regions, num_variants, num_horizons]
                first_time_mask = first_time_mask.unsqueeze(-1).expand_as(target).to(self.device)
            
            task.update_metrics(pred, target, mask, first_time_mask=first_time_mask)
        
        return total_loss
    
