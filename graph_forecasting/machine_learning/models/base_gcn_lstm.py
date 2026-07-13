"""
BaseGCN_LSTM: port of Panagopoulos et al. 2020 MPNN_LSTM.

Direct translation of the `MPNN_LSTM` class from
https://github.com/geopanag/pandemic_tgnn/blob/master/code/models.py.

"""

from typing import Dict, List

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GCNConv

from .abstract_region_gnn import AbstractRegionGNN
from .components import PaperPredictionHead, temporal_window_with_source
from ..tasks import Task
from ..training.trainer import TrainingConfig


class BaseGCN_LSTM(AbstractRegionGNN):
    """
    MPNN_LSTM (Panagopoulos et al. 2020) for region node prediction.

    """

    def __init__(
        self,
        tasks: List[Task],
        region_input_indices: List[int],
        training_config: TrainingConfig,
        hidden_dim: int = 64,
        num_layers: int = 2,
        window_size: int = 8,
        region_edge_types: List[str] = None,
        dropout: float = 0.5,
        only_positive_outputs: bool = True,
        residual_head: bool = False,
    ):
        """
        Args:
            tasks: List of Task objects (only region node prediction supported).
            region_input_indices: Indices into the region feature matrix to use as input.
            training_config: Training configuration (LR, scheduler params, etc.).
            hidden_dim: Width of every GCN output, LSTM hidden state, and the fc1 projection.
            num_layers: Number of GCN layers per snapshot (K in the paper). Default 2.
            window_size: Number of historical snapshots fed through the LSTM stack.
            region_edge_types: Which region-region edge type names to use
                (default: ['mobility']).
            dropout: Dropout probability used between GCN layers and inside the
                prediction head.
            only_positive_outputs: If True (default, paper-faithful), the
                `PaperPredictionHead` appends a trailing ReLU after fc2 to
                clamp outputs to [0, ∞).
        """
        # AbstractRegionGNN.__init__ validates tasks (region-only). We pass
        # concat_original_features=False because the raw-input skip enters here
        # via the explicit feature_history skip below, not via the decoder.
        super().__init__(
            tasks=tasks,
            region_input_indices=region_input_indices,
            training_config=training_config,
            hidden_dim=hidden_dim,
            concat_original_features=False,
            region_edge_types=region_edge_types,
            dropout=dropout,
            residual_head=residual_head,
        )
        self.save_hyperparameters(ignore=['tasks', 'training_config'])
        self.num_layers = num_layers
        self.window_size = window_size

        # Per-edge-type GCN stacks (first layer takes raw features — no input projection,
        # matching the paper: `conv1 = GCNConv(nfeat, nhid)`).
        self.gcn_layers = nn.ModuleDict()
        self.batch_norms = nn.ModuleDict()
        for edge_type in self.region_edge_types:
            self.gcn_layers[edge_type] = nn.ModuleList()
            self.batch_norms[edge_type] = nn.ModuleList()
            in_dim = self.region_input_dim
            for _ in range(num_layers):
                self.gcn_layers[edge_type].append(
                    GCNConv(in_dim, hidden_dim, add_self_loops=True)
                )
                self.batch_norms[edge_type].append(nn.BatchNorm1d(hidden_dim))
                in_dim = hidden_dim

        self.relu = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)

        # LSTM stack. Paper hardcodes K=2 so rnn1 takes 2*nhid as input; for arbitrary
        # K it's num_layers * hidden_dim (the width of the per-snapshot intermediate concat).
        self.rnn1 = nn.LSTM(num_layers * hidden_dim, hidden_dim, 1)
        self.rnn2 = nn.LSTM(hidden_dim, hidden_dim, 1)

        # Per-task prediction head
        cat_dim = 2 * hidden_dim + window_size * self.region_input_dim
        for task in tasks:
            num_horizons = len(task.config.horizons)
            num_features = len(task.config.target_columns) if task.config.target_columns else 1
            self.decoders[task.name] = PaperPredictionHead(
                input_dim=cat_dim,
                hidden_dim=hidden_dim,
                num_horizons=num_horizons,
                num_output_features=num_features,
                dropout=dropout,
                only_positive_outputs=only_positive_outputs,
            )

    def _get_history(self, graph: HeteroData) -> List[HeteroData]:
        """
        Read the fixed-length history list from the graph object.
        """
        if not hasattr(graph, 'history_graphs') or graph.history_graphs is None:
            raise ValueError("Graph must have history_graphs attribute for BaseGCN_LSTM")
        history = graph.history_graphs
        if len(history) == 0:
            raise ValueError("Empty history_graphs in graph object")
        if len(history) != self.window_size:
            raise ValueError(
                f"BaseGCN_LSTM: expected window_size={self.window_size} historical "
                f"snapshots, got len(history_graphs)={len(history)}."
            )
        # None entries (timesteps before the dataset start) are zero-padded in forward().
        return history

    def _encode_snapshot(
        self,
        region_features: torch.Tensor,
        edge_index_dict: Dict[str, torch.Tensor],
        edge_attr_dict: Dict[str, torch.Tensor],
    ) -> torch.Tensor:

        x = region_features
        intermediate = []
        for layer_idx in range(self.num_layers):
            layer_outputs = []
            for edge_type in self.region_edge_types:
                if edge_type not in edge_index_dict:
                    continue
                edge_index = edge_index_dict[edge_type]
                edge_weight = edge_attr_dict.get(edge_type, None)
                if edge_weight is not None and edge_weight.dim() == 2:
                    edge_weight = edge_weight.squeeze(-1)
                gcn = self.gcn_layers[edge_type][layer_idx]
                bn = self.batch_norms[edge_type][layer_idx]
                # Paper activation order: GCN -> ReLU -> BN -> Dropout.
                out = gcn(x, edge_index, edge_weight=edge_weight)
                out = self.dropout_layer(bn(self.relu(out)))
                layer_outputs.append(out)
            if layer_outputs:
                x = torch.stack(layer_outputs, dim=0).sum(dim=0)
            intermediate.append(x)
        # Per-snapshot concat: [H_1, H_2, ..., H_K]. Note H_0 is NOT included here
        # (different from BaseGCN's end-of-stack concat which does include H_0).
        return torch.cat(intermediate, dim=-1)

    def forward(self, graph: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Args:
            graph: HeteroData snapshot whose `history_graphs` attribute holds the
                window of historical snapshots.

        Returns:
            Dict mapping task names to prediction tensors of shape
            [num_regions, num_horizons, num_output_features].
        """
        # Pad/trim history window to exactly W snapshots, then shift it to end at the
        # source week t (so the LSTM sees the same most-recent snapshot as the snapshot
        # models; history_graphs only spans t-W..t-1).
        history = self._get_history(graph)
        window = temporal_window_with_source(history, graph)

        # Per-snapshot GCN encoding -> [N, K*H] each; collect raw features for the skip.
        per_snapshot_embeddings = []
        region_features_sequence = []
        device = next(self.parameters()).device
        num_regions = graph["region"].x.shape[0]
        for hist_graph in window:
            if hist_graph is None:
                # No graph this timestep (window reaches before the dataset start) -> zeros.
                region_features_sequence.append(
                    torch.zeros(num_regions, self.region_input_dim, device=device))
                per_snapshot_embeddings.append(
                    torch.zeros(num_regions, self.rnn1.input_size, device=device))
                continue
            region_features, edge_index_dict, edge_attr_dict = self._extract_features(hist_graph)
            region_features_sequence.append(region_features)
            per_snapshot_embeddings.append(
                self._encode_snapshot(region_features, edge_index_dict, edge_attr_dict)
            )

        gcn_sequence = torch.stack(per_snapshot_embeddings, dim=0)
        num_regions = gcn_sequence.shape[1]

        out1, (hn1, _) = self.rnn1(gcn_sequence)
        _, (hn2, _) = self.rnn2(out1)

        # Temporal embedding: concat both LSTMs' final hidden states. [N, 2H]
        lstm_emb = torch.cat([hn1[0, :, :], hn2[0, :, :]], dim=1)

        # Feature-history skip.
        feature_history = (
            torch.stack(region_features_sequence, dim=0)
            .transpose(0, 1)
            .contiguous()
            .view(num_regions, -1)
        )

        combined = torch.cat([lstm_emb, feature_history], dim=1)

        predictions = {task.name: self.decoders[task.name](combined) for task in self.tasks}
        # Optional residual head: prediction = current_value + Δ (persistence default).
        return self._apply_residual_head(predictions, graph)
