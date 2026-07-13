"""
VariantGNN_LSTM: temporal version of the heterogeneous "Variant Hybrid" GNN.
"""
from typing import Dict, List

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .abstract_variant_gat import AbstractVariantGAT
from .variant_gnn import _VariantGNNEncoder, _VariantGNNHeads
from .components import temporal_window_with_source
from ..tasks import Task
from ..training.trainer import TrainingConfig


class VariantGNN_LSTM(_VariantGNNHeads, AbstractVariantGAT):
    """Temporal heterogeneous "Variant Hybrid" GNN."""

    def __init__(
        self,
        tasks: List[Task],
        region_input_indices: List[int],
        variant_input_indices: List[int],
        edge_input_indices: List[int],
        training_config: TrainingConfig,
        hidden_dim: int = 64,
        num_gat_layers: int = 2,
        window_size: int = 8,
        graph_layer_heads: int = 8,
        concat_original_features: bool = True,
        region_edge_types: List[str] = None,
        dropout: float = 0.5,
        use_l2_norm: bool = False,
        residual_head: bool = False,
    ):
        super().__init__(
            tasks=tasks,
            region_input_indices=region_input_indices,
            variant_input_indices=variant_input_indices,
            edge_input_indices=edge_input_indices,
            training_config=training_config,
            hidden_dim=hidden_dim,
            concat_original_features=concat_original_features,
            region_edge_types=region_edge_types,
            link_decoder_type="mlp",
            dropout=dropout,
            residual_head=residual_head,
        )
        self.save_hyperparameters(ignore=['tasks', 'training_config'])
        self.window_size = window_size
        self.num_gat_layers = num_gat_layers
        self.use_l2_norm = use_l2_norm

        self.encoder = _VariantGNNEncoder(
            region_input_dim=self.region_input_dim,
            variant_input_dim=self.variant_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gat_layers,
            region_edge_types=self.region_edge_types,
            edge_dim_region_variant=self.edge_input_dim,
            dropout=dropout,
            graph_layer_heads=graph_layer_heads,
        )

        # The encoder emits the wide K*hidden JK concat per snapshot; the LSTM
        # consumes that and projects to hidden_dim.
        wide_dim = num_gat_layers * hidden_dim

        # Region temporal stack: two stacked single-layer LSTMs.
        self.region_rnn1 = nn.LSTM(wide_dim, hidden_dim, 1)
        self.region_rnn2 = nn.LSTM(hidden_dim, hidden_dim, 1)
        # Variant temporal stack: parallel to region, independent weights.
        self.variant_rnn1 = nn.LSTM(wide_dim, hidden_dim, 1)
        self.variant_rnn2 = nn.LSTM(hidden_dim, hidden_dim, 1)

        # Post-LSTM fc1 projections: [2*hidden temporal] + [window * raw features].
        self.region_fc1 = nn.Linear(
            2 * hidden_dim + window_size * self.region_input_dim, hidden_dim
        )
        self.variant_fc1 = nn.Linear(
            2 * hidden_dim + window_size * self.variant_input_dim, hidden_dim
        )

        self.dropout_layer = nn.Dropout(dropout)
        self.activation = nn.ReLU()

        # Heads consume the hidden_dim post-LSTM embeddings.
        self._build_three_heads(region_signal_dim=hidden_dim, variant_signal_dim=hidden_dim)

    def _get_history(self, graph: HeteroData):
        if not hasattr(graph, 'history_graphs') or graph.history_graphs is None:
            raise ValueError("Graph must have history_graphs attribute for VariantGNN_LSTM")
        history = graph.history_graphs
        if len(history) == 0:
            raise ValueError("Empty history_graphs in graph object")
        if len(history) != self.window_size:
            raise ValueError(
                f"VariantGNN_LSTM: expected window_size={self.window_size} historical "
                f"snapshots, got len(history_graphs)={len(history)}."
            )
        # None entries (timesteps before the dataset start) are zero-padded in forward().
        return history

    def forward(self, graph: HeteroData) -> Dict[str, torch.Tensor]:
        # Shift the W-snapshot window to end at the source week t so the LSTM, the
        # feature skip, and the current-edge matrix all use the same most-recent
        # snapshot as the snapshot models (history_graphs only spans t-W..t-1).
        history = self._get_history(graph)
        window = temporal_window_with_source(history, graph)

        # 1. Per-snapshot encoding -> wide region & variant concats + raw features.
        region_seq = []
        variant_seq = []
        region_feat_seq = []
        variant_feat_seq = []
        device = next(self.parameters()).device
        num_regions = graph["region"].x.shape[0]
        num_variants = graph["variant"].x.shape[0]
        for hist_graph in window:
            if hist_graph is None:
                # No graph this timestep (window reaches before the dataset start) -> zeros.
                region_feat_seq.append(torch.zeros(num_regions, self.region_input_dim, device=device))
                variant_feat_seq.append(torch.zeros(num_variants, self.variant_input_dim, device=device))
                region_seq.append(torch.zeros(num_regions, self.region_rnn1.input_size, device=device))
                variant_seq.append(torch.zeros(num_variants, self.variant_rnn1.input_size, device=device))
                continue
            region_features, variant_features, edge_index_dict, edge_attr_dict = \
                self._extract_features(hist_graph)
            region_feat_seq.append(region_features)
            variant_feat_seq.append(variant_features)
            region_wide, variant_wide = self.encoder(
                region_features, variant_features, edge_index_dict, edge_attr_dict)
            region_seq.append(region_wide)
            variant_seq.append(variant_wide)

        # 2. Stack to (seq_len, num_nodes, wide_dim) for the LSTMs.
        region_sequence = torch.stack(region_seq, dim=0)
        variant_sequence = torch.stack(variant_seq, dim=0)
        num_regions = region_sequence.shape[1]
        num_variants = variant_sequence.shape[1]

        # 3a. Region temporal stack: rnn2 consumes rnn1's sequence output.
        region_lstm_out, (region_hn1, _) = self.region_rnn1(region_sequence)
        _, (region_hn2, _) = self.region_rnn2(region_lstm_out)
        region_temporal_emb = torch.cat([region_hn1[0], region_hn2[0]], dim=1)

        # 3b. Variant temporal stack: same pattern, independent weights.
        variant_lstm_out, (variant_hn1, _) = self.variant_rnn1(variant_sequence)
        _, (variant_hn2, _) = self.variant_rnn2(variant_lstm_out)
        variant_temporal_emb = torch.cat([variant_hn1[0], variant_hn2[0]], dim=1)

        # 4. Feature-history skip: flatten the W raw-feature snapshots per node.
        region_skip = (
            torch.stack(region_feat_seq, dim=0).transpose(0, 1).contiguous().view(num_regions, -1)
        )
        variant_skip = (
            torch.stack(variant_feat_seq, dim=0).transpose(0, 1).contiguous().view(num_variants, -1)
        )

        # 5. Combine + project back to hidden_dim, then activation/dropout.
        region_final = self.dropout_layer(self.activation(
            self.region_fc1(torch.cat([region_temporal_emb, region_skip], dim=1))))
        variant_final = self.dropout_layer(self.activation(
            self.variant_fc1(torch.cat([variant_temporal_emb, variant_skip], dim=1))))

        # 6. Current edge matrix from the most recent snapshot = the source week t
        #    (window[-1]), matching the snapshot models and the persistence baseline.
        recent = window[-1]
        current_edge_matrix = (
            self._get_current_edge_matrix(recent, num_regions, num_variants)
            if recent is not None
            else torch.zeros(num_regions, num_variants, device=device)
        )

        # 7. Dispatch the three heads using the most recent raw features.
        return self._dispatch_three_heads(
            region_final, variant_final,
            region_feat_seq[-1], variant_feat_seq[-1],
            current_edge_matrix, graph,
        )
