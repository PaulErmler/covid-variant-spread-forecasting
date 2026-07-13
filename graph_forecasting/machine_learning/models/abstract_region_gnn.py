"""
Abstract parents for the homogeneous, region-only GNN family.

"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .abstract_gnn_model import AbstractGNNModel
from .components import NodeDecoder, REGION_REGION_EDGE_TYPES_MAP, add_persistence_anchor
from ..tasks import Task
from ..config import TASK_TYPE_NODE_PREDICTION
from ..training.trainer import TrainingConfig


class AbstractRegionGNN(AbstractGNNModel):
    """
    Abstract parent for homogeneous, region-only GNN models.

    Adds region-specific logic on top of `AbstractGNNModel`: task validation
    (region node prediction only), feature extraction with per-edge-type mapping,
    decoder construction, and the snapshot/LSTM training & validation hooks.

    Subclasses must:
      1. Build `self.encoder` in their `__init__`.
      2. Call `self._create_decoders()` after the encoder is set.
      3. Implement `forward()` (or inherit from one of the concrete intermediates).
    """

    def __init__(
        self,
        tasks: List[Task],
        region_input_indices: List[int],
        training_config: TrainingConfig,
        hidden_dim: int,
        concat_original_features: bool,
        region_edge_types: Optional[List[str]],
        dropout: float,
        residual_head: bool = False,
    ):
        """
        Args:
            tasks: List of Task objects (only region node prediction supported).
            region_input_indices: Indices into the region feature matrix to use as input.
            training_config: Training configuration (LR, scheduler params, etc.).
            hidden_dim: Hidden dimension shared by the encoder and decoders.
            concat_original_features: If True, the decoder concatenates the original
                (raw) region features with the encoder output before predicting.
            region_edge_types: Which region-region edge type names to use
                (default: ['mobility']).
            dropout: Dropout probability used by the encoder and decoders.
            residual_head: If True, the decoder output is treated as a delta on the
                most recent observed value rather than the absolute prediction.
        """
        super().__init__()
        self._validate_tasks(tasks)

        self.tasks = tasks
        self.task_dict = {task.name: task for task in tasks}
        self.region_input_indices = region_input_indices
        self.variant_input_indices = []
        self.hidden_dim = hidden_dim
        self.concat_original_features = concat_original_features
        self.region_edge_types = region_edge_types or ['mobility']
        self.training_config = training_config
        self.dropout = dropout
        self.residual_head = residual_head

        self.region_input_dim = len(region_input_indices)

        # Normalization buffers, initialized to identity; set before training via
        # `set_normalization_stats`. Kept as buffers so they move with the module.
        self.register_buffer("region_mean", torch.zeros(self.region_input_dim))
        self.register_buffer("region_std", torch.ones(self.region_input_dim))

        # Decoders are filled in by `_create_decoders()` after the subclass
        # has built `self.encoder`.
        self.decoders = nn.ModuleDict()

    @classmethod
    def _validate_tasks(cls, tasks: List[Task]) -> None:
        for task in tasks:
            if task.task_type != TASK_TYPE_NODE_PREDICTION:
                raise ValueError(
                    f"{cls.__name__} only supports node prediction tasks. "
                    f"Got task '{task.name}' with type '{task.task_type}'."
                )
            if task.config.target_node_type != "region":
                raise ValueError(
                    f"{cls.__name__} only supports region node prediction. "
                    f"Got task '{task.name}' targeting '{task.config.target_node_type}'."
                )

    def _create_decoders(self, embedding_dim: Optional[int] = None) -> None:
        """
        Build per-task NodeDecoders.

        Args:
            embedding_dim: Width of the embedding tensor each decoder will
                consume. Defaults to `self.hidden_dim` (snapshot models).
                LSTM subclasses that skip an intermediate fc1 projection pass
                the wide LSTM-concat dimension here.
        """
        for task in self.tasks:
            num_horizons = len(task.config.horizons)
            num_features = len(task.config.target_columns) if task.config.target_columns else 1

            self.decoders[task.name] = NodeDecoder(
                hidden_dim=self.hidden_dim,
                node_input_dim=self.region_input_dim,
                num_horizons=num_horizons,
                num_output_features=num_features,
                embedding_dim=embedding_dim,
                concat_original_features=self.concat_original_features,
                only_positive_outputs=False,
                dropout=self.dropout,
            )

    def set_normalization_stats(self, stats: Dict[str, torch.Tensor]) -> None:
        self.region_mean.copy_(stats["region_mean"])
        self.region_std.copy_(stats["region_std"])

    def _extract_features(
        self,
        graph: HeteroData,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        device = next(self.parameters()).device

        region_features = graph["region"].x[:, self.region_input_indices].to(device)

        # Z-score normalisation. `region_mean`/`region_std` are registered buffers
        # that default to (0, 1), so this is a no-op until `set_normalization_stats()`
        # has been called with real per-feature statistics.
        region_features = (region_features - self.region_mean) / (self.region_std + 1e-8)

        assert not torch.isnan(region_features).any(), \
            f"NaN values found in region features. Check region_input_indices: {self.region_input_indices}"
        assert not torch.isinf(region_features).any(), \
            f"Inf values found in region features. Check region_input_indices: {self.region_input_indices}"

        edge_index_dict: Dict[str, torch.Tensor] = {}
        edge_attr_dict: Dict[str, torch.Tensor] = {}

        for edge_type_name in self.region_edge_types:
            if edge_type_name not in REGION_REGION_EDGE_TYPES_MAP:
                raise ValueError(f"Unknown region-region edge type: {edge_type_name}")
            hetero_edge_type = REGION_REGION_EDGE_TYPES_MAP[edge_type_name]

            if hetero_edge_type in graph.edge_types:
                edge_index_dict[edge_type_name] = graph[hetero_edge_type].edge_index.to(device)

                edge_attr = getattr(graph[hetero_edge_type], 'edge_attr', None)
                if edge_attr is not None:
                    # GCNConv consumes this as edge_weight, so it must stay non-negative.
                    edge_attr = edge_attr.to(device).clamp_min(0)
                    edge_attr_dict[edge_type_name] = edge_attr

        return region_features, edge_index_dict, edge_attr_dict

    def _decode_region(
        self,
        region_emb: torch.Tensor,
        original_region_features: torch.Tensor,
        graph: HeteroData,
    ) -> Dict[str, torch.Tensor]:
        """Run every region-node decoder; shared by snapshot and LSTM variants.

        When `self.residual_head` is set, the decoder output is treated as a delta
        on top of the current target value (prediction = current_value + delta)
        """
        orig = original_region_features if self.concat_original_features else None
        predictions = {task.name: self.decoders[task.name](region_emb, orig) for task in self.tasks}
        return self._apply_residual_head(predictions, graph)

    def _apply_residual_head(
        self,
        predictions: Dict[str, torch.Tensor],
        graph: HeteroData,
    ) -> Dict[str, torch.Tensor]:
        """If `self.residual_head` is set, turn each node-prediction output into a
        delta on top of the current target value (prediction = current_value + Δ),
        so persistence is the default. No-op otherwise. Shared by `_decode_region`
        and the paper-head forwards (BaseGCN / BaseGCN_LSTM)."""
        if not self.residual_head:
            return predictions
        for task in self.tasks:
            if task.task_type == TASK_TYPE_NODE_PREDICTION:
                predictions[task.name] = add_persistence_anchor(predictions[task.name], graph, task)
        return predictions

    # forward() is declared abstract on AbstractGNNModel.
    # _compute_loss, on_validation_epoch_end, and predict_step also live there.

    def training_step(self, batch: HeteroData, batch_idx: int) -> torch.Tensor:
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

    def on_validation_epoch_start(self) -> None:
        for task in self.tasks:
            task.reset_metrics()

    def validation_step(self, batch: HeteroData, batch_idx: int) -> torch.Tensor:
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

            task.update_metrics(pred, target, mask)

        return total_loss


class AbstractRegionGNN_Snapshot(AbstractRegionGNN):
    """
    Snapshot forward: extract features, encode, decode.

    Used by BaseGCN, BaseGCN_sum, BaseGAT — every concrete subclass just builds
    its encoder and inherits this forward.
    """

    def forward(self, graph: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Args:
            graph: HeteroData snapshot.

        Returns:
            Dict mapping task names to prediction tensors.
        """
        region_features, edge_index_dict, edge_attr_dict = self._extract_features(graph)
        region_emb = self.encoder(region_features, edge_index_dict, edge_attr_dict)
        return self._decode_region(region_emb, region_features, graph)


class AbstractRegionGNN_LSTM(AbstractRegionGNN):
    """
    Temporal forward over a window of historical graphs.

    Each snapshot is passed through the shared `self.encoder`; the resulting
    region embeddings are stacked along the time axis and fed through two stacked
    LSTM layers. The concatenation of both layers' final hidden states is
    combined with a flattened feature history and fed **directly** to the
    per-task `NodeDecoder` 

    The decoder receives an embedding of width
        `2*hidden_dim + window_size * region_input_dim`
    instead of `hidden_dim`. The optional concat-original skip on top of that
    still works because `NodeDecoder` decouples embedding width from internal
    hidden width.

    Used by BaseGCN_sum_LSTM, BaseGAT_LSTM
    """

    def __init__(
        self,
        tasks: List[Task],
        region_input_indices: List[int],
        training_config: TrainingConfig,
        hidden_dim: int,
        window_size: int,
        concat_original_features: bool,
        region_edge_types: Optional[List[str]],
        dropout: float,
        residual_head: bool = False,
    ):
        """
        Args:
            tasks: List of Task objects (only region node prediction supported).
            region_input_indices: Indices into the region feature matrix to use as input.
            training_config: Training configuration (LR, scheduler params, etc.).
            hidden_dim: Hidden dimension shared by the encoder, LSTM, and decoder internals.
            window_size: Number of historical snapshots fed through the LSTM.
                Must match `len(graph.history_graphs)` at forward time.
            concat_original_features: If True, the decoder concatenates the most recent
                raw region features with the LSTM output before predicting.
            region_edge_types: Which region-region edge type names to use
                (default: ['mobility']).
            dropout: Dropout probability used by the encoder and decoders.
            residual_head: If True, the decoder output is treated as a delta on the
                most recent observed value rather than the absolute prediction.
        """
        super().__init__(
            tasks=tasks,
            region_input_indices=region_input_indices,
            training_config=training_config,
            hidden_dim=hidden_dim,
            concat_original_features=concat_original_features,
            region_edge_types=region_edge_types,
            dropout=dropout,
            residual_head=residual_head,
        )
        self.window_size = window_size

        # Two stacked single-layer LSTMs (matches Panagopoulos et al.).
        self.rnn1 = nn.LSTM(hidden_dim, hidden_dim, 1)
        self.rnn2 = nn.LSTM(hidden_dim, hidden_dim, 1)

    def _build_decoders(self) -> None:
        """Wraps `_create_decoders` with the LSTM-aware embedding width."""
        decoder_embedding_dim = 2 * self.hidden_dim + self.window_size * self.region_input_dim
        self._create_decoders(embedding_dim=decoder_embedding_dim)

    def _get_history(self, graph: HeteroData) -> List[HeteroData]:
        """
        Return the fixed-length history list directly from the graph.

        The dataloader builds `history_graphs` with a constant node set across
        all snapshots

        Validates that:
        - the attribute exists and is non-empty,
        - its length matches `self.window_size`,
        - there are no `None` entries (which would indicate an upstream build failure).
        """
        if not hasattr(graph, 'history_graphs') or graph.history_graphs is None:
            raise ValueError(
                f"Graph must have a non-empty `history_graphs` attribute for {type(self).__name__}"
            )

        history = graph.history_graphs
        if len(history) == 0:
            raise ValueError("Empty history_graphs in graph object")

        if len(history) != self.window_size:
            raise ValueError(
                f"{type(self).__name__}: expected window_size={self.window_size} historical "
                f"snapshots, got len(history_graphs)={len(history)}."
            )
        # None entries (timesteps before the dataset start) are zero-padded in forward().
        return history

    def forward(self, graph: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Args:
            graph: HeteroData snapshot whose `history_graphs` attribute holds the
                window of historical snapshots (length must equal `window_size`).

        Returns:
            Dict mapping task names to prediction tensors.
        """
        history = self._get_history(graph)

        # Per-snapshot homogeneous encoding through the shared encoder.
        region_embeddings_sequence: List[torch.Tensor] = []
        region_features_sequence: List[torch.Tensor] = []   # kept for the feature-history skip

        device = next(self.parameters()).device
        num_regions = graph["region"].x.shape[0]
        for hist_graph in history:
            if hist_graph is None:
                # No graph this timestep (window reaches before the dataset start) -> zeros.
                region_features_sequence.append(
                    torch.zeros(num_regions, self.region_input_dim, device=device))
                region_embeddings_sequence.append(
                    torch.zeros(num_regions, self.rnn1.input_size, device=device))
                continue
            region_features, edge_index_dict, edge_attr_dict = self._extract_features(hist_graph)
            region_features_sequence.append(region_features)
            region_embeddings_sequence.append(
                self.encoder(region_features, edge_index_dict, edge_attr_dict)
            )

        # Stack embeddings for the LSTM (seq_len, batch, features).
        region_sequence = torch.stack(region_embeddings_sequence, dim=0)
        num_regions = region_sequence.shape[1]

        # Two stacked LSTM layers; concat both layers' final hidden states.
        region_lstm_out, (hn1, _) = self.rnn1(region_sequence)
        _, (hn2, _) = self.rnn2(region_lstm_out)
        region_temporal_emb = torch.cat([hn1[0, :, :], hn2[0, :, :]], dim=1)

        # Feature-history skip: flatten the historical feature snapshots per region.
        region_skip_sequence = (
            torch.stack(region_features_sequence, dim=0)
            .transpose(0, 1)
            .contiguous()
            .view(num_regions, -1)
        )

        region_final_emb = torch.cat([region_temporal_emb, region_skip_sequence], dim=1)

        # Decode using the most recent raw features for the optional concat-skip.
        return self._decode_region(region_final_emb, region_features_sequence[-1], graph)
