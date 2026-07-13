"""
Link prediction task for predicting future edge existence.

This task handles prediction of whether edges will exist in the future,
specifically for region-variant edges in the COVID-19 prediction context.
"""

from typing import Optional
import torch
from torch_geometric.data import HeteroData

from .base_task import Task, TaskConfig
from ..config import TASK_TYPE_LINK_PREDICTION, LOSS_BCE_WITH_LOGITS


class LinkPredictionTask(Task):
    """
    Task for predicting future edge existence.
    
    Extracts targets from graph.region_variant_edge_exists_future which has
    shape [num_regions, num_variants, num_future_steps].
    
    The task predicts binary edge existence (0 or 1) for each 
    (region, variant, horizon) combination.
    
    Example:
        config = TaskConfig(
            name="variant_spread_prediction",
            task_type="link_prediction",
            target_edge_type=("region", "has", "variant"),
            horizons=[0, 1, 2, 3],  # First 4 horizons
            loss_fn="bce_with_logits",
            metrics=["accuracy", "auc_roc", "precision", "recall"],
        )
        task = LinkPredictionTask(config)
    """
    
    def __init__(self, config: TaskConfig):
        """
        Initialize LinkPredictionTask.
        
        Args:
            config: TaskConfig with task_type="link_prediction".
        
        Raises:
            ValueError: If config.task_type is not "link_prediction".
        """
        if config.task_type != TASK_TYPE_LINK_PREDICTION:
            raise ValueError(
                f"LinkPredictionTask requires task_type='{TASK_TYPE_LINK_PREDICTION}', "
                f"got '{config.task_type}'"
            )
        
        # Link prediction trains on raw logits, so always use BCE-with-logits.
        if config.loss_fn != LOSS_BCE_WITH_LOGITS:
            config.loss_fn = LOSS_BCE_WITH_LOGITS
        
        super().__init__(config)
        
        # Training mode flag for negative sampling
        self._is_training = True
        # Negative sampling ratio (negatives per positive)
        self._negative_sampling_ratio = config.negative_sampling_ratio
    
    def set_training_mode(self, is_training: bool) -> None:
        """
        Set training mode for negative sampling.
        
        Args:
            is_training: If True, uses balanced negative sampling in get_mask().
                        If False, uses all edges (no sampling).
        """
        self._is_training = is_training
    
    def is_training(self) -> bool:
        """
        Check if task is in training mode.
        
        Returns:
            True if in training mode (uses negative sampling), False otherwise.
        """
        return self._is_training
    
    def set_negative_sampling_ratio(self, ratio: float) -> None:
        """
        Set the negative sampling ratio.
        
        Args:
            ratio: Number of negative samples per positive sample.
                   1.0 = equal positives and negatives
                   9.0 = 9 negatives per positive (default)
                   2.0 = twice as many negatives as positives
                   0.5 = half as many negatives as positives
        
        Raises:
            ValueError: If ratio is not positive.
        """
        if ratio <= 0:
            raise ValueError(f"negative_sampling_ratio must be positive, got {ratio}")
        self._negative_sampling_ratio = ratio
    
    def get_negative_sampling_ratio(self) -> float:
        """
        Get the current negative sampling ratio.
        
        Returns:
            The negative sampling ratio.
        """
        return self._negative_sampling_ratio
    
    @property
    def target_edge_type(self) -> tuple:
        """Return the target edge type tuple."""
        return self.config.target_edge_type
    
    def get_targets(self, graph: HeteroData) -> torch.Tensor:
        """
        Extract target tensor for edge existence.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Target tensor with shape [num_regions, num_variants, len(horizons)].
            Values are 0.0 (edge doesn't exist) or 1.0 (edge exists).
        """
        # [num_regions, num_variants, num_future_steps]
        edge_exists = graph.region_variant_edge_exists_future

        horizons = self.config.horizons
        targets = edge_exists[:, :, horizons]

        return targets.float()
    
    def _source_variant_exists(self, graph: HeteroData, num_variants: int,
                               device: torch.device) -> torch.Tensor:
        """Boolean [num_variants] of variants present at the source time t.

        Spread is only defined for variants that already exist somewhere at t; we never predict emergence of never-seen variants. 
        """
        exists = getattr(graph["variant"], "variant_exists", None)
        if exists is None:
            return torch.ones(num_variants, dtype=torch.bool, device=device)
        return exists.to(device=device, dtype=torch.bool)

    def get_mask(self, graph: HeteroData) -> Optional[torch.Tensor]:
        """
        Get validity mask for targets, gated by source-time variant existence.

        Spread (link) prediction is restricted to variants that already exist at the
        source time t — we predict their spread into other regions, not the emergence
        of never-seen variants. Variants absent at t are excluded from both training
        and evaluation.

        During training: balanced negative sampling over EXISTING variants only.
        During validation/test: full region×horizon grid for EXISTING variants only.

        Args:
            graph: HeteroData graph object.

        Returns:
            Boolean mask tensor of shape [num_regions, num_variants, len(horizons)].
        """
        # Targets: [num_regions, num_variants, len(horizons)]
        edge_exists = graph.region_variant_edge_exists_future
        horizons = self.config.horizons
        targets = edge_exists[:, :, horizons]  # [R, V, H]
        num_regions, num_variants, num_horizons = targets.shape

        # exists_rv[r, v] = variant v exists at the source time t.
        variant_exists = self._source_variant_exists(graph, num_variants, targets.device)
        exists_rv = variant_exists.unsqueeze(0).expand(num_regions, -1)  # [R, V]

        # During validation/test: score every (region, horizon) for existing variants.
        if not self._is_training:
            return (
                exists_rv.unsqueeze(-1)
                .expand(num_regions, num_variants, num_horizons)
                .contiguous()
            )

        # During training: balanced negative sampling, restricted to existing variants.
        mask = torch.zeros_like(targets, dtype=torch.bool)

        for h in range(num_horizons):
            target_h = targets[:, :, h] & exists_rv   # positives among existing variants
            neg_h = (~targets[:, :, h]) & exists_rv    # negatives among existing variants

            positive_indices = torch.nonzero(target_h, as_tuple=False)  # [num_pos, 2]
            negative_indices = torch.nonzero(neg_h, as_tuple=False)     # [num_neg, 2]

            num_pos = positive_indices.shape[0]
            num_neg = negative_indices.shape[0]

            # Keep all positives.
            if num_pos > 0:
                mask[positive_indices[:, 0], positive_indices[:, 1], h] = True

            # Sample ratio * num_pos negatives, capped at what's available.
            if num_pos > 0 and num_neg > 0:
                num_neg_to_sample = int(num_pos * self._negative_sampling_ratio)
                num_neg_to_sample = min(num_neg_to_sample, num_neg)

                if num_neg_to_sample > 0:
                    sampled_neg_idx = torch.randperm(num_neg)[:num_neg_to_sample]
                    sampled_negatives = negative_indices[sampled_neg_idx]

                    mask[sampled_negatives[:, 0], sampled_negatives[:, 1], h] = True

        return mask
    
    def get_variant_exists_mask(self, graph: HeteroData) -> torch.Tensor:
        """
        Get mask for variants that exist at the current time.
        
        This can be used to filter predictions to only consider
        variants that are already known to exist.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Boolean mask of shape [num_variants].
        """
        return graph["variant"].variant_exists
    
    def get_output_dim(self, graph: HeteroData) -> int:
        """
        Get the output dimension for this task.
        
        For link prediction, output is [num_regions, num_variants, num_horizons]
        flattened per region-variant pair.
        
        Args:
            graph: Sample graph to infer dimensions from.
        
        Returns:
            Number of horizons (output per region-variant pair).
        """
        return len(self.config.horizons)
    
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
            predictions: Model predictions (various shapes depending on model).
            graph: Graph for getting dimensions.
        
        Returns:
            Reshaped predictions with shape [num_regions, num_variants, num_horizons].
        """
        num_regions = self.get_num_regions(graph)
        num_variants = self.get_num_variants(graph)
        num_horizons = len(self.config.horizons)
        
        return predictions.view(num_regions, num_variants, num_horizons)
    
    def get_current_edges(self, graph: HeteroData) -> torch.Tensor:
        """
        Get the current edge existence matrix.
        
        This can be used to identify which edges already exist
        vs which are new predictions.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Boolean tensor of shape [num_regions, num_variants] indicating
            current edge existence.
        """
        edge_type = self.target_edge_type
        if edge_type in graph.edge_types:
            edge_index = graph[edge_type].edge_index
            num_regions = self.get_num_regions(graph)
            num_variants = self.get_num_variants(graph)

            # Densify the sparse edge index.
            current_edges = torch.zeros(num_regions, num_variants, dtype=torch.bool)
            if edge_index.numel() > 0:
                current_edges[edge_index[0], edge_index[1]] = True
            return current_edges

        # No current edges of this type.
        return torch.zeros(
            self.get_num_regions(graph),
            self.get_num_variants(graph),
            dtype=torch.bool,
        )
    
    def get_first_time_edge_mask(self, graph: HeteroData) -> torch.Tensor:
        """
        Get mask for edges that would be appearing for the first time.
        
        An edge is "first time" if it doesn't currently exist.
        
        Args:
            graph: HeteroData graph object.
        
        Returns:
            Boolean tensor of shape [num_regions, num_variants] where True
            indicates the edge doesn't currently exist.
        """
        current_edges = self.get_current_edges(graph)
        return ~current_edges

