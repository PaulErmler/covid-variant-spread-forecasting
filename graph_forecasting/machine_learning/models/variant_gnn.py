"""
VariantGNN: the "Variant Hybrid" — a heterogeneous GNN that keeps BaseGCN's
region pipeline and wires variant nodes in via bipartite GATv2 message passing.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, GCNConv, GraphNorm, Linear

from .abstract_variant_gat import AbstractVariantGAT
from .components import (
    REGION_REGION_EDGE_TYPES_MAP,
    VARIANT_TO_REGION_EDGE,
    REGION_TO_VARIANT_EDGE,
    add_persistence_anchor,
    PaperPredictionHead,
    NodeDecoder,
    CosineLinkDecoder,
)
from ..config import (
    TASK_TYPE_NODE_PREDICTION,
    TASK_TYPE_LINK_PREDICTION,
    TASK_TYPE_EDGE_ATTRIBUTE,
)
from ..tasks import Task
from ..training.trainer import TrainingConfig


class _VariantGNNEncoder(nn.Module):
    """Heterogeneous encoder: region<->region by GCN (mobility-weighted),
    region<->variant by bipartite GATv2 with an explicit learnable variant skip.
    Returns the wide jumping-knowledge concats for BOTH node streams:
    `region_wide = [H1_r..HK_r]`, `variant_wide = [H1_v..HK_v]`.
    """

    def __init__(
        self,
        region_input_dim: int,
        variant_input_dim: int,
        hidden_dim: int,
        num_layers: int,
        region_edge_types: List[str],
        edge_dim_region_variant: int,
        dropout: float,
        graph_layer_heads: int = 8,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.region_edge_types = region_edge_types or ["mobility"]

        # Per-layer modules. Each layer owns distinct convs so the lazy
        # ``(-1, -1)`` / ``-1`` input dims are inferred per layer (layer 0 sees
        # raw feature widths, later layers see ``hidden_dim``).
        self.region_region_convs = nn.ModuleList()  # GCN per (layer, edge_type)
        self.v_to_r_convs = nn.ModuleList()         # variant -> region (GAT)
        self.r_to_v_convs = nn.ModuleList()         # region -> variant (GAT)
        self.variant_skips = nn.ModuleList()        # explicit learnable variant skip
        self.region_norms = nn.ModuleList()
        self.variant_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        for _ in range(num_layers):
            rr = nn.ModuleDict()
            for et in self.region_edge_types:
                rr[et] = GCNConv(-1, hidden_dim, add_self_loops=True)
            self.region_region_convs.append(rr)
            # Heads apply to the bipartite GAT convs only (region<->region is a
            # GCN). concat=False averages heads, so outputs stay hidden_dim.
            # v->r: no residual — the region keeps its own features via the GCN
            # self-loop above (one residual per dst node type).
            self.v_to_r_convs.append(GATv2Conv(
                (-1, -1), hidden_dim, heads=graph_layer_heads, concat=False,
                edge_dim=edge_dim_region_variant, add_self_loops=False))
            # r->v: the ONLY conv into the variant dst. Bipartite edges have no
            # self-loops, so we add an explicit learnable skip lin(x_variant)
            # (PyG-documented `conv(x) + lin(x)` pattern) to preserve the
            # variant's own features across layers.
            self.r_to_v_convs.append(GATv2Conv(
                (-1, -1), hidden_dim, heads=graph_layer_heads, concat=False,
                edge_dim=edge_dim_region_variant, add_self_loops=False))
            self.variant_skips.append(Linear(-1, hidden_dim))
            self.region_norms.append(nn.BatchNorm1d(hidden_dim))
            # GraphNorm on the variant stream: robust to the small/variable
            # number of variant nodes per snapshot. Region keeps BatchNorm1d
            # (stable county count, BaseGCN-faithful).
            self.variant_norms.append(GraphNorm(hidden_dim))
            self.dropouts.append(nn.Dropout(dropout))
        self.relu = nn.ReLU()

    def forward(
        self,
        region_features: torch.Tensor,
        variant_features: torch.Tensor,
        edge_index_dict: Dict,
        edge_attr_dict: Optional[Dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_attr_dict = edge_attr_dict or {}
        x_region = region_features
        x_variant = variant_features
        region_collected = []  # H1_r..HK_r
        variant_collected = []  # H1_v..HK_v

        for i in range(self.num_layers):
            # region: sum of GCN(mobility, edge_weight) over edge types + GAT(v->r).
            r_out = []
            for et in self.region_edge_types:
                het = REGION_REGION_EDGE_TYPES_MAP[et]
                if het not in edge_index_dict:
                    continue
                ea = edge_attr_dict.get(het)  # mobility weight [E] or [E, 1]
                ew = ea.squeeze(-1) if (ea is not None and ea.dim() == 2) else ea
                r_out.append(self.region_region_convs[i][et](
                    x_region, edge_index_dict[het], edge_weight=ew))
            if VARIANT_TO_REGION_EDGE in edge_index_dict:
                r_out.append(self.v_to_r_convs[i](
                    (x_variant, x_region), edge_index_dict[VARIANT_TO_REGION_EDGE],
                    edge_attr=edge_attr_dict.get(VARIANT_TO_REGION_EDGE)))
            r_agg = torch.stack(r_out, 0).sum(0) if r_out else torch.zeros_like(x_region)

            # variant: GAT(r->v) message + explicit learnable skip lin(x_variant).
            v_skip = self.variant_skips[i](x_variant)
            if REGION_TO_VARIANT_EDGE in edge_index_dict:
                v_msg = self.r_to_v_convs[i](
                    (x_region, x_variant), edge_index_dict[REGION_TO_VARIANT_EDGE],
                    edge_attr=edge_attr_dict.get(REGION_TO_VARIANT_EDGE))
                v_agg = v_msg + v_skip
            else:
                v_agg = v_skip

            # BaseGCN recipe: (conv [+ skip]) -> ReLU -> Norm -> Dropout.
            x_region = self.dropouts[i](self.region_norms[i](self.relu(r_agg)))
            x_variant = self.dropouts[i](self.variant_norms[i](self.relu(v_agg)))
            region_collected.append(x_region)
            variant_collected.append(x_variant)

        region_wide = torch.cat(region_collected, dim=-1)    # [N_r, K*hidden]
        variant_wide = torch.cat(variant_collected, dim=-1)  # [N_v, K*hidden]
        return region_wide, variant_wide


class _VariantGNNHeads:
    """Shared three-head construction + dispatch for VariantGNN / VariantGNN_LSTM.

    `region_signal_dim` / `variant_signal_dim` are the widths of the learned
    representation each side feeds the heads (the wide JK concat for the snapshot
    model; `hidden_dim` post-LSTM embeddings for the temporal model). The raw
    features are prepended when `concat_original_features` is set, mirroring
    BaseGCN's `[raw, H1..HK]` head input.
    """

    def _build_three_heads(self, region_signal_dim: int, variant_signal_dim: int) -> None:
        add_region = self.region_input_dim if self.concat_original_features else 0
        add_variant = self.variant_input_dim if self.concat_original_features else 0
        region_head_in = region_signal_dim + add_region
        variant_pair_in = variant_signal_dim + add_variant

        for task in self.tasks:
            num_horizons = len(task.config.horizons)
            if task.task_type == TASK_TYPE_NODE_PREDICTION:
                num_features = len(task.config.target_columns) if task.config.target_columns else 1
                if task.config.target_node_type == "region":
                    # BaseGCN's head on [raw, H1..HK]; signed output for the residual head.
                    self.decoders[task.name] = PaperPredictionHead(
                        input_dim=region_head_in,
                        hidden_dim=self.hidden_dim,
                        num_horizons=num_horizons,
                        num_output_features=num_features,
                        dropout=self.dropout,
                        only_positive_outputs=False,
                    )
                else:  # variant
                    self.decoders[task.name] = NodeDecoder(
                        hidden_dim=self.hidden_dim,
                        node_input_dim=self.variant_input_dim,
                        num_horizons=num_horizons,
                        num_output_features=num_features,
                        embedding_dim=variant_signal_dim,
                        concat_original_features=self.concat_original_features,
                        only_positive_outputs=False,
                        dropout=self.dropout,
                    )
            elif task.task_type == TASK_TYPE_LINK_PREDICTION:
                self.decoders[task.name] = CosineLinkDecoder(
                    region_in_dim=region_head_in,
                    variant_in_dim=variant_pair_in,
                    hidden_dim=self.hidden_dim,
                    num_horizons=num_horizons,
                    dropout=self.dropout,
                )
            elif task.task_type == TASK_TYPE_EDGE_ATTRIBUTE:
                raise NotImplementedError(
                    "VariantGNN implements region-node, variant-node, and link "
                    "(cosine) heads; edge-attribute prediction is not wired."
                )
            else:
                raise ValueError(f"Unknown task type: {task.task_type}")

    def _dispatch_three_heads(
        self,
        region_signal: torch.Tensor,
        variant_signal: torch.Tensor,
        raw_region: torch.Tensor,
        raw_variant: torch.Tensor,
        current_edge_matrix: torch.Tensor,
        graph: HeteroData,
    ) -> Dict[str, torch.Tensor]:
        if self.concat_original_features:
            region_full = torch.cat([raw_region, region_signal], dim=-1)
            variant_full = torch.cat([raw_variant, variant_signal], dim=-1)
            orig_variant = raw_variant
        else:
            region_full, variant_full = region_signal, variant_signal
            orig_variant = None

        predictions: Dict[str, torch.Tensor] = {}
        for task in self.tasks:
            decoder = self.decoders[task.name]
            if task.task_type == TASK_TYPE_NODE_PREDICTION:
                if task.config.target_node_type == "region":
                    predictions[task.name] = decoder(region_full)
                else:
                    predictions[task.name] = decoder(variant_signal, orig_variant)
                if self.residual_head:
                    predictions[task.name] = add_persistence_anchor(
                        predictions[task.name], graph, task)
            elif task.task_type == TASK_TYPE_LINK_PREDICTION:
                predictions[task.name] = decoder(
                    region_full, variant_full, None, None, current_edge_matrix)
            else:
                raise ValueError(f"Unknown task type: {task.task_type}")
        return predictions


class VariantGNN(_VariantGNNHeads, AbstractVariantGAT):
    """Heterogeneous "Variant Hybrid" GNN (snapshot)."""

    def __init__(
        self,
        tasks: List[Task],
        region_input_indices: List[int],
        variant_input_indices: List[int],
        edge_input_indices: List[int],
        training_config: TrainingConfig,
        hidden_dim: int = 64,
        num_gat_layers: int = 2,
        graph_layer_heads: int = 8,
        concat_original_features: bool = True,
        region_edge_types: List[str] = None,
        dropout: float = 0.5,
        use_l2_norm: bool = False,
        residual_head: bool = False,
    ):
        """
        Args:
            tasks: region-node, variant-node, and/or link tasks (any combination).
            region_input_indices / variant_input_indices / edge_input_indices:
                feature-column indices for region nodes, variant nodes, and
                region<->variant edges.
            training_config: LR / scheduler configuration.
            hidden_dim: width of every conv output and the head hidden layer.
            num_gat_layers: number of message-passing layers (K).
            graph_layer_heads: attention heads on the bipartite GATv2 convs.
            concat_original_features: prepend raw features to the JK concat in the heads.
            region_edge_types: region-region edge type names (default ['mobility']).
            dropout: dropout used in the encoder and the heads.
            use_l2_norm: accepted for config parity but unused — the link head does
                its own L2-norm, and the node heads need un-normalized (raw-scale)
                embeddings for regression.
            residual_head: node prediction = current value + learned delta.
        """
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

        # Both streams emit the wide K*hidden jumping-knowledge concat.
        wide_dim = num_gat_layers * hidden_dim
        self._build_three_heads(region_signal_dim=wide_dim, variant_signal_dim=wide_dim)

    def forward(self, graph: HeteroData) -> Dict[str, torch.Tensor]:
        region_features, variant_features, edge_index_dict, edge_attr_dict = \
            self._extract_features(graph)
        region_wide, variant_wide = self.encoder(
            region_features, variant_features, edge_index_dict, edge_attr_dict)
        num_regions = region_features.shape[0]
        num_variants = variant_features.shape[0]
        current_edge_matrix = self._get_current_edge_matrix(graph, num_regions, num_variants)
        return self._dispatch_three_heads(
            region_wide, variant_wide,
            region_features, variant_features,
            current_edge_matrix, graph,
        )
