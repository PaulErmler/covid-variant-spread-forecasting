"""
Shared components for the GNN model hierarchy.

Provides reusable preprocessing layers, message-passing blocks, encoders,
and task-specific decoders used by:
- BaseGCN  / BaseGCN_LSTM       (Panagopoulos et al. 2020)
- BaseGCN_sum / BaseGCN_sum_LSTM (sum-skip GCN, constant-width modification)
- BaseGAT  / BaseGAT_LSTM        (homogeneous GAT + MLP pre + optional L2 norm + learnable skip)
- VariantGAT / VariantGAT_LSTM   (heterogeneous bipartite GAT, multi-task)
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, GraphNorm


def persistence_residual(graph, task) -> torch.Tensor:
    """Residual-head anchor: the current value of `task`'s target column(s),
    broadcast to the task's horizons. Used so a model can predict
    `current_value + learned_delta`.

    """
    node_type = task.config.target_node_type
    current_x = graph[node_type].x
    if getattr(task, "_column_indices", None) is None:
        task.get_targets(graph)  # resolve + cache _column_indices
    assert getattr(task, "_column_indices", None) is not None, (
        f"task {task.name!r}: target column indices were not resolved by get_targets()"
    )
    current = current_x[:, task._column_indices]  # [num_nodes, num_columns]
    if getattr(task.config, "apply_log1p_to_target", False):
        current = torch.log1p(torch.clamp_min(current, 0.0))
    num_horizons = len(task.config.horizons)
    return current.unsqueeze(1).expand(-1, num_horizons, -1).contiguous()


def temporal_window_with_source(history, graph):
    """LSTM input window that ends at the source week ``t``.

    ``history`` (``graph.history_graphs``) holds the W snapshots ``t-W .. t-1`` —
    ``get_historical_dates`` deliberately excludes the source date ``t``. The non-LSTM
    snapshot models encode ``t`` directly, so for parity the LSTM must too: drop the
    oldest snapshot and append the source graph ``t`` as the most-recent element,
    keeping the window length W unchanged. ``window[-1]`` is then ``t`` (never None),
    matching the snapshot models and the persistence baseline.
    """
    return list(history[1:]) + [graph]


def add_persistence_anchor(prediction: torch.Tensor, graph, task) -> torch.Tensor:
    """Turn a node-prediction `delta` into `current_value + delta` (residual head)."""
    anchor = persistence_residual(graph, task).to(prediction.device)
    # The anchor must line up exactly with the decoder output (same nodes,
    # horizons, target columns); a mismatch would broadcast silently and corrupt
    # the residual prediction instead of erroring.
    assert anchor.shape == prediction.shape, (
        f"residual-head shape mismatch for task {task.name!r}: "
        f"anchor {tuple(anchor.shape)} != prediction {tuple(prediction.shape)}"
    )
    return prediction + anchor


# Preprocessing Layers

class MLPPreprocessing(nn.Module):
    """
    2-layer MLP preprocessing for node features.
    Projects input features to hidden_dim.
    """
    
    def __init__(self, num_inputs: int, hidden_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(num_inputs, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [num_nodes, num_inputs]
        Returns:
            [num_nodes, hidden_dim]
        """
        return self.layers(x)


# HeteroGAT Block (Message Passing)

# Canonical PyG edge-type tuples for the heterogeneous graph schema.
# Imported by the abstract model classes; do not redefine elsewhere.
REGION_REGION_EDGE_TYPES_MAP = {
    'neighbourhood': ('region', 'neighbourhood', 'region'),
    'distance':      ('region', 'distance', 'region'),
    'mobility':      ('region', 'mobility', 'region'),
}
VARIANT_TO_REGION_EDGE = ('variant', 'in', 'region')
REGION_TO_VARIANT_EDGE = ('region', 'has', 'variant')


class HeteroGATBlock(nn.Module):
    """
    Heterogeneous GATv2 block. Mirrors BaseGAT's per-conv residual pattern.

    Handles bipartite message passing between:
    - region <-> region (mobility, distance, neighbourhood edges) with self-loops
    - region <-> variant (has/in edges) without self-loops

    Skip connections are PyG's built-in `residual=True` on each conv that writes
    to its own dst node type (region-region for region dst, r→v for variant dst).
    The bipartite v→r conv stays `residual=False` so each dst node type has
    exactly **one** learnable residual per layer — same invariant as BaseGAT.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 2,
        graph_layer_heads: int = 1,
        region_edge_types: List[str] = None,
        edge_dim_region_region: int = 1,
        edge_dim_region_variant: int = 1,
        dropout: float = 0.5,
    ):
        """
        Args:
            hidden_dim: Hidden dimension for all layers and both node types.
            num_layers: Number of HeteroGAT layers.
            graph_layer_heads: Number of attention heads (output averaged: `concat=False`).
            region_edge_types: List of region-region edge type names to use
                (default: ['mobility']).
            edge_dim_region_region: Edge feature dim for region-region edges.
            edge_dim_region_variant: Edge feature dim for region-variant edges.
            dropout: Dropout probability applied after GraphNorm + ReLU.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.region_edge_types = region_edge_types or ['mobility']
        self.dropout_p = dropout

        # Per-layer per-edge-type GATv2 convs (replaces a single PyG `HeteroConv`
        # per layer). Three groups, one per direction the messages flow:
        #   * region_region_convs[i][edge_type_name]  ((region, et, region))
        #   * v_to_r_convs[i]                         ((variant, in, region))
        #   * r_to_v_convs[i]                         ((region,  has, variant))
        self.region_region_convs = nn.ModuleList()
        self.v_to_r_convs = nn.ModuleList()
        self.r_to_v_convs = nn.ModuleList()

        # Post-aggregation per-node-type modules (GraphNorm -> ReLU -> Dropout).
        # GraphNorm normalises per-graph across the node dimension, with a
        # learnable per-feature shift α on the subtracted mean — robust to small/variable node counts 
        #
        # No block-level skip Linears - we use PyG's `residual=True` on each conv that writes to its own dst node type (region-region for region,
        # r→v for variant). The bipartite v→r conv keeps residual=False so the
        # region node has exactly one learnable residual per layer (matching
        # BaseGAT's "one residual per dst" invariant).
        self.region_graph_norms = nn.ModuleList()
        self.variant_graph_norms = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()

        for _ in range(num_layers):
            # Region-region convs: residual=True so each one owns its dst-self
            # skip (PyG adds `Linear(in, out, bias=False)(x_region)` to the conv
            # output internally). Mirrors BaseGAT exactly.
            rr_layer = nn.ModuleDict()
            for edge_type_name in self.region_edge_types:
                if edge_type_name not in REGION_REGION_EDGE_TYPES_MAP:
                    raise ValueError(f"Unknown region-region edge type: {edge_type_name}")
                rr_layer[edge_type_name] = GATv2Conv(
                    -1, hidden_dim,
                    heads=graph_layer_heads, concat=False,
                    edge_dim=edge_dim_region_region,
                    add_self_loops=True,
                    residual=True,
                )
            self.region_region_convs.append(rr_layer)

            # Bipartite convs. Self-loops disabled — undefined for src != dst.
            # v→r writes into region dst, but region already gets its residual
            # from the region-region convs above, so this one stays residual=False
            # (BaseGAT's "one residual per dst" invariant).
            self.v_to_r_convs.append(GATv2Conv(
                (-1, -1), hidden_dim,
                heads=graph_layer_heads, concat=False,
                edge_dim=edge_dim_region_variant,
                add_self_loops=False,
                residual=False,
            ))
            # r→v writes into variant dst and is the *only* conv into variant,
            # so it owns the variant residual: residual=True.
            self.r_to_v_convs.append(GATv2Conv(
                (-1, -1), hidden_dim,
                heads=graph_layer_heads, concat=False,
                edge_dim=edge_dim_region_variant,
                add_self_loops=False,
                residual=True,
            ))

            self.region_graph_norms.append(GraphNorm(hidden_dim))
            self.variant_graph_norms.append(GraphNorm(hidden_dim))
            self.dropout_layers.append(nn.Dropout(dropout))

        # Per-layer ReLU activation (one per message-passing layer)
        self.acts = nn.ModuleList([nn.ReLU() for _ in range(num_layers)])

    def forward(
        self,
        region_features: torch.Tensor,
        variant_features: torch.Tensor,
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        edge_attr_dict: Optional[Dict[Tuple[str, str, str], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            region_features: [num_regions, hidden_dim] post-preprocessing inputs.
            variant_features: [num_variants, hidden_dim] post-preprocessing inputs.
            edge_index_dict: edge indices keyed by (src, rel, dst) edge type tuple.
            edge_attr_dict: edge attributes keyed by (src, rel, dst) edge type tuple.

        Returns:
            (region_embeddings, variant_embeddings): both [num_nodes, hidden_dim].
        """
        if edge_attr_dict is None:
            edge_attr_dict = {}

        x_region, x_variant = region_features, variant_features

        for i in range(self.num_layers):
            # 1. Per-edge-type message passing.
            region_outputs: List[torch.Tensor] = []
            variant_outputs: List[torch.Tensor] = []

            # Region-region edges.
            for edge_type_name in self.region_edge_types:
                het = REGION_REGION_EDGE_TYPES_MAP[edge_type_name]
                if het not in edge_index_dict:
                    continue
                region_outputs.append(self.region_region_convs[i][edge_type_name](
                    x_region,
                    edge_index_dict[het],
                    edge_attr=edge_attr_dict.get(het),
                ))

            # Variant -> region (bipartite).
            if VARIANT_TO_REGION_EDGE in edge_index_dict:
                region_outputs.append(self.v_to_r_convs[i](
                    (x_variant, x_region),
                    edge_index_dict[VARIANT_TO_REGION_EDGE],
                    edge_attr=edge_attr_dict.get(VARIANT_TO_REGION_EDGE),
                ))

            # Region -> variant (bipartite).
            if REGION_TO_VARIANT_EDGE in edge_index_dict:
                variant_outputs.append(self.r_to_v_convs[i](
                    (x_region, x_variant),
                    edge_index_dict[REGION_TO_VARIANT_EDGE],
                    edge_attr=edge_attr_dict.get(REGION_TO_VARIANT_EDGE),
                ))

            # 2. Sum across edge types (HeteroConv aggr='sum' equivalent).
            region_agg = (
                torch.stack(region_outputs, dim=0).sum(dim=0)
                if region_outputs else torch.zeros_like(x_region)
            )
            variant_agg = (
                torch.stack(variant_outputs, dim=0).sum(dim=0)
                if variant_outputs else torch.zeros_like(x_variant)
            )

            # 3. Skip connections are inside the convs themselves
            #    (residual=True on region-region and r→v convs — see __init__).
            #    Matches BaseGAT's "one learnable residual per dst" pattern.

            # 4. Post-process per node type: GraphNorm -> ReLU -> Dropout.
            x_region = self.dropout_layers[i](self.acts[i](self.region_graph_norms[i](region_agg)))
            x_variant = self.dropout_layers[i](self.acts[i](self.variant_graph_norms[i](variant_agg)))

        return x_region, x_variant


# Encoder

class VariantGATEncoder(nn.Module):
    """
    Full encoder for VariantGAT: MLP preprocessing + HeteroGAT message passing + optional L2 norm.

    Returns both region and variant embeddings.
    """

    def __init__(
        self,
        region_input_dim: int,
        variant_input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        region_edge_types: List[str] = None,
        edge_dim_region_region: int = 1,
        edge_dim_region_variant: int = 1,
        dropout: float = 0.5,
        use_l2_norm: bool = False,
    ):
        """
        Args:
            region_input_dim: Number of input region features.
            variant_input_dim: Number of input variant features.
            hidden_dim: Hidden dimension throughout the encoder.
            num_layers: Number of HeteroGAT layers.
            region_edge_types: Region-region edge type names to use (default: ['mobility']).
            edge_dim_region_region: Edge feature dim for region-region edges.
            edge_dim_region_variant: Edge feature dim for region-variant bipartite edges.
            dropout: Dropout probability passed to the HeteroGAT block.
            use_l2_norm: If True, L2-normalize embeddings along the feature axis after
                message passing. Default off; opt in per experiment.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_l2_norm = use_l2_norm

        # Per-node-type 2-layer MLP preprocessing: raw features -> hidden_dim.
        self.region_preprocessing = MLPPreprocessing(region_input_dim, hidden_dim)
        self.variant_preprocessing = MLPPreprocessing(variant_input_dim, hidden_dim)

        # Heterogeneous message-passing block with per-layer per-node-type learnable skip.
        self.gat_block = HeteroGATBlock(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            region_edge_types=region_edge_types,
            edge_dim_region_region=edge_dim_region_region,
            edge_dim_region_variant=edge_dim_region_variant,
            dropout=dropout,
        )

    def forward(
        self,
        region_features: torch.Tensor,
        variant_features: torch.Tensor,
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        edge_attr_dict: Optional[Dict[Tuple[str, str, str], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            region_features: [num_regions, region_input_dim].
            variant_features: [num_variants, variant_input_dim].
            edge_index_dict: edge indices keyed by (src, rel, dst) edge type tuple.
            edge_attr_dict: edge attributes keyed by (src, rel, dst) edge type tuple.

        Returns:
            (region_embeddings, variant_embeddings): both [num_nodes, hidden_dim].
        """
        # 1. Per-node-type preprocessing to project both streams into hidden_dim.
        region_h = self.region_preprocessing(region_features)
        variant_h = self.variant_preprocessing(variant_features)

        # 2. Heterogeneous bipartite message passing.
        region_emb, variant_emb = self.gat_block(
            region_h, variant_h, edge_index_dict, edge_attr_dict
        )

        # 3. Optional L2 normalisation (rarely on by default).
        if self.use_l2_norm:
            region_emb = F.normalize(region_emb, p=2, dim=1)
            variant_emb = F.normalize(variant_emb, p=2, dim=1)

        return region_emb, variant_emb


# Homogeneous GCN Blocks

class GCNBlockSum(nn.Module):
    """
    Homogeneous GCN block with pure-sum residual skip (constant width).

    Per layer: `x = sum_over_edge_types(prelu(bn(GCNConv(x)))) + x`. All layers
    share `hidden_dim`; depth is freely adjustable. Used by BaseGCN_sum.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 2,
        region_edge_types: List[str] = None,
        edge_dim: int = 1,
        dropout: float = 0.5,
    ):
        """
        Args:
            hidden_dim: Hidden dimension for all layers.
            num_layers: Number of GCN layers.
            region_edge_types: List of region-region edge type names to use
                (default: ['mobility']).
            edge_dim: Edge feature dimension (typically 1 for weighted region edges).
            dropout: Dropout probability applied after ReLU.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.region_edge_types = region_edge_types or ['mobility']
        self.edge_dim = edge_dim
        self.dropout_p = dropout

        # One GCNConv + GraphNorm stack per edge type per layer.
        self.gcn_layers = nn.ModuleDict()
        self.graph_norms = nn.ModuleDict()

        for edge_type in self.region_edge_types:
            self.gcn_layers[edge_type] = nn.ModuleList()
            self.graph_norms[edge_type] = nn.ModuleList()

            for _ in range(num_layers):
                # `-1` => lazy input dim inference at first forward.
                self.gcn_layers[edge_type].append(
                    GCNConv(-1, hidden_dim, add_self_loops=True)
                )
                self.graph_norms[edge_type].append(GraphNorm(hidden_dim))

        # Per-layer ReLU activation (matching the per-layer GraphNorm),
        # shared across edge types within a layer.
        self.acts = nn.ModuleList([nn.ReLU() for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        region_features: torch.Tensor,
        edge_index_dict: Dict[str, torch.Tensor],
        edge_attr_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_features: [num_regions, hidden_dim] post-projection inputs.
            edge_index_dict: edge indices [2, num_edges] keyed by edge-type name.
            edge_attr_dict: edge weights/attributes keyed by edge-type name.

        Returns:
            region_embeddings: [num_regions, hidden_dim].
        """
        if edge_attr_dict is None:
            edge_attr_dict = {}

        x = region_features

        for layer_idx in range(self.num_layers):
            # Stash input for the sum-skip residual added after message passing.
            residual = x

            layer_outputs = []

            # One GCN pass per edge type (mobility / distance / neighbourhood).
            for edge_type in self.region_edge_types:
                if edge_type not in edge_index_dict:
                    continue

                edge_index = edge_index_dict[edge_type]
                edge_weight = edge_attr_dict.get(edge_type, None)

                # GCNConv expects edge_weight as a 1D tensor.
                if edge_weight is not None and edge_weight.dim() == 2:
                    edge_weight = edge_weight.squeeze(-1)

                gcn_layer = self.gcn_layers[edge_type][layer_idx]
                gn = self.graph_norms[edge_type][layer_idx]

                out = gcn_layer(x, edge_index, edge_weight=edge_weight)
                out = self.acts[layer_idx](gn(out))
                out = self.dropout(out)

                layer_outputs.append(out)

            # Sum outputs across all edge types (HeteroConv-style aggregation).
            if layer_outputs:
                x = torch.stack(layer_outputs, dim=0).sum(dim=0)

            # Pure-sum residual: identity skip, no learnable params.
            x = x + residual

        return x


# Homogeneous GAT Block

class GATBlock(nn.Module):
    """
    Homogeneous GATv2 block with PyG's built-in learnable skip.

    Used by BaseGAT. Supports multiple region-region edge types — per-layer outputs
    across edge types are summed before the post-processing. 
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 4,
        region_edge_types: List[str] = None,
        edge_dim: int = 1,
        graph_layer_heads: int = 1,
        dropout: float = 0.5,
    ):
        """
        Args:
            hidden_dim: Hidden dimension for all layers.
            num_layers: Number of GAT layers.
            region_edge_types: List of region-region edge type names to use
                (default: ['mobility']).
            edge_dim: Edge feature dimension consumed by GATv2's attention.
            graph_layer_heads: Number of attention heads (output is averaged: `concat=False`).
            dropout: Dropout probability applied after ReLU.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.region_edge_types = region_edge_types or ['mobility']
        self.edge_dim = edge_dim
        self.dropout_p = dropout


        self.gat_layers = nn.ModuleDict()
        for edge_type in self.region_edge_types:
            self.gat_layers[edge_type] = nn.ModuleList()
            for _ in range(num_layers):
                self.gat_layers[edge_type].append(
                    GATv2Conv(
                        hidden_dim,
                        hidden_dim,
                        heads=graph_layer_heads,
                        concat=False,
                        edge_dim=edge_dim,
                        add_self_loops=True,
                        residual=True,
                    )
                )

        # Per-layer post-processing (applied once after summing across edge types).
        self.graph_norms = nn.ModuleList(
            [GraphNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.dropout_layers = nn.ModuleList(
            [nn.Dropout(dropout) for _ in range(num_layers)]
        )

        # Per-layer ReLU activation (matching per-layer GraphNorm/Dropout).
        self.acts = nn.ModuleList([nn.ReLU() for _ in range(num_layers)])

    def forward(
        self,
        region_features: torch.Tensor,
        edge_index_dict: Dict[str, torch.Tensor],
        edge_attr_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_features: [num_regions, hidden_dim] post-preprocessing inputs.
            edge_index_dict: edge indices keyed by edge-type name.
            edge_attr_dict: edge attributes keyed by edge-type name (consumed by GATv2 attention).

        Returns:
            region_embeddings: [num_regions, hidden_dim].
        """
        if edge_attr_dict is None:
            edge_attr_dict = {}

        x = region_features

        for layer_idx in range(self.num_layers):
            # 1. Run one GATv2 pass per edge type (residual is inside each conv).
            layer_outputs = []
            for edge_type in self.region_edge_types:
                if edge_type not in edge_index_dict:
                    continue
                edge_index = edge_index_dict[edge_type]
                edge_attr = edge_attr_dict.get(edge_type, None)
                gat_layer = self.gat_layers[edge_type][layer_idx]
                layer_outputs.append(gat_layer(x, edge_index, edge_attr=edge_attr))

            # 2. Sum across edge types into a single [N, hidden_dim] tensor.
            if layer_outputs:
                agg = torch.stack(layer_outputs, dim=0).sum(dim=0)
            else:
                agg = torch.zeros_like(x)

            # 3. Post-process: GraphNorm -> ReLU -> Dropout.
            x = self.dropout_layers[layer_idx](
                self.acts[layer_idx](self.graph_norms[layer_idx](agg))
            )

        return x


# Homogeneous Encoders

class BaseGCNSumEncoder(nn.Module):
    """
    Encoder for BaseGCN_sum: MLP preprocessing -> GCNBlockSum (pure sum residual)
    -> optional L2 normalization.

    Region nodes only.
    """

    def __init__(
        self,
        region_input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        region_edge_types: List[str] = None,
        edge_dim: int = 1,
        dropout: float = 0.5,
        use_l2_norm: bool = False,
    ):
        """
        Args:
            region_input_dim: Number of input region features.
            hidden_dim: Hidden dimension throughout the encoder.
            num_layers: Number of GCN layers in the sum-skip block.
            region_edge_types: Region-region edge type names to use (default: ['mobility']).
            edge_dim: Edge feature dimension for region-region edges.
            dropout: Dropout probability passed to the GCN block.
            use_l2_norm: If True, L2-normalize embeddings along the feature axis
                after message passing. Default off; opt in per experiment.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.region_input_dim = region_input_dim
        self.region_edge_types = region_edge_types or ['mobility']
        self.use_l2_norm = use_l2_norm

        # 2-layer MLP preprocessing (Linear -> ReLU -> Linear -> ReLU).
        self.region_preprocessing = MLPPreprocessing(region_input_dim, hidden_dim)

        # Constant-width sum-skip GCN stack.
        self.gcn_block = GCNBlockSum(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            region_edge_types=region_edge_types,
            edge_dim=edge_dim,
            dropout=dropout,
        )

    def forward(
        self,
        region_features: torch.Tensor,
        edge_index_dict: Dict[str, torch.Tensor],
        edge_attr_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_features: [num_regions, region_input_dim] raw features.
            edge_index_dict: edge indices keyed by edge-type name.
            edge_attr_dict: edge weights/attributes keyed by edge-type name.

        Returns:
            region_embeddings: [num_regions, hidden_dim].
        """
        # 1. Preprocess with the 2-layer MLP.
        region_h = self.region_preprocessing(region_features)
        # 2. Sum-skip GCN message passing.
        region_emb = self.gcn_block(region_h, edge_index_dict, edge_attr_dict)
        # 3. Optional L2 normalisation.
        if self.use_l2_norm:
            region_emb = F.normalize(region_emb, p=2, dim=1)
        return region_emb


class BaseGATEncoder(nn.Module):
    """
    Encoder for BaseGAT: MLP preprocessing -> GATBlock (GATv2 with PyG's built-in
    learnable skip, `residual=True`) -> optional L2 normalization.

    """

    def __init__(
        self,
        region_input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        region_edge_types: List[str] = None,
        edge_dim: int = 1,
        graph_layer_heads: int = 1,
        dropout: float = 0.5,
        use_l2_norm: bool = False,
    ):
        """
        Args:
            region_input_dim: Number of input region features.
            hidden_dim: Hidden dimension throughout the encoder.
            num_layers: Number of GATv2 layers.
            region_edge_types: Region-region edge type names to use (default: ['mobility']).
            edge_dim: Edge feature dimension consumed by GATv2 attention.
            graph_layer_heads: Number of attention heads (output averaged: `concat=False`).
            dropout: Dropout probability passed to the GAT block.
            use_l2_norm: If True, L2-normalize embeddings along the feature axis after
                message passing. Default off; opt in per experiment.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.region_input_dim = region_input_dim
        self.region_edge_types = region_edge_types or ['mobility']
        self.use_l2_norm = use_l2_norm

        # 2-layer MLP preprocessing (Linear -> ReLU -> Linear -> ReLU).
        self.region_preprocessing = MLPPreprocessing(region_input_dim, hidden_dim)

        # GATv2 stack with PyG's built-in learnable skip (`residual=True`).
        self.gat_block = GATBlock(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            region_edge_types=region_edge_types,
            edge_dim=edge_dim,
            graph_layer_heads=graph_layer_heads,
            dropout=dropout,
        )

    def forward(
        self,
        region_features: torch.Tensor,
        edge_index_dict: Dict[str, torch.Tensor],
        edge_attr_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_features: [num_regions, region_input_dim] raw features.
            edge_index_dict: edge indices keyed by edge-type name.
            edge_attr_dict: edge attributes keyed by edge-type name (consumed by GATv2 attention).

        Returns:
            region_embeddings: [num_regions, hidden_dim].
        """
        # 1. Preprocess with the 2-layer MLP.
        region_h = self.region_preprocessing(region_features)
        # 2. GATv2 stack with built-in learnable skip per layer.
        region_emb = self.gat_block(region_h, edge_index_dict, edge_attr_dict)
        # 3. Optional L2 normalisation (rarely on by default).
        if self.use_l2_norm:
            region_emb = F.normalize(region_emb, p=2, dim=1)
        return region_emb


# Task-Specific Decoders


class PaperPredictionHead(nn.Module):
    """
    Paper's `fc1 → ReLU → Dropout → fc2 → (optional ReLU)` prediction head,
    reshaping to `[num_nodes, num_horizons, num_output_features]`.

    Implements the prediction head from https://github.com/geopanag/pandemic_tgnn/blob/master/code/models.py 

    Args:
        input_dim: Width of the encoder output that this head consumes
            (e.g. `region_input_dim + K*hidden_dim` for MPNN; or
            `2*hidden_dim + window*region_input_dim` for MPNN_LSTM).
        hidden_dim: fc1 output width (and fc2 input width).
        num_horizons: Number of prediction horizons.
        num_output_features: Number of output features per horizon.
        dropout: Dropout probability between fc1 and fc2.
        only_positive_outputs: If True (default, paper-faithful), append a
            trailing `nn.ReLU()` after fc2 to clamp outputs to [0, ∞).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_horizons: int,
        num_output_features: int,
        dropout: float,
        only_positive_outputs: bool = True,
    ):
        super().__init__()
        self.num_horizons = num_horizons
        self.num_output_features = num_output_features
        output_dim = num_horizons * num_output_features

        layers = [
            nn.Linear(input_dim, hidden_dim),    # paper's fc1
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),   # paper's fc2
        ]
        if only_positive_outputs:
            layers.append(nn.ReLU())             # paper's trailing ReLU on fc2 output
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).view(-1, self.num_horizons, self.num_output_features)




class NodeDecoder(nn.Module):
    """
    Decoder for node prediction tasks (region or variant).

    Architecture: Linear -> ReLU -> Dropout -> Linear -> (optional Softplus).
    Optionally concatenates the raw input features with the node embedding before
    the first Linear, so the decoder sees both the encoded representation and
    the original signal.

    The decoder consumes embeddings of `embedding_dim` (defaults to `hidden_dim`).
    For snapshot models the encoder output is `[N, hidden_dim]`, so the default
    works. LSTM models can pass the wide concat `[N, 2H + W·F_r]` directly by
    setting `embedding_dim` to the correct width — no separate `fc1` projection
    is needed.

    Output: [num_nodes, num_horizons, num_features].
    """

    def __init__(
        self,
        hidden_dim: int,
        node_input_dim: int,
        num_horizons: int,
        num_output_features: int,
        embedding_dim: Optional[int] = None,
        concat_original_features: bool = True,
        only_positive_outputs: bool = True,
        dropout: float = 0.5,
    ):
        """
        Args:
            hidden_dim: Internal width of the decoder (the output of the first
                Linear). For snapshot models this is also the embedding width.
            node_input_dim: Raw input feature dimension for the node type;
                added to the decoder's input width when concat_original_features=True.
            num_horizons: Number of prediction horizons.
            num_output_features: Number of output features per horizon.
            embedding_dim: Width of the embedding tensor passed into the
                decoder. Defaults to `hidden_dim` (snapshot models). For LSTM
                models that skip the fc1 projection, pass the wide concat
                dimension (e.g. `2*hidden_dim + window_size*node_input_dim`).
            concat_original_features: If True, the original raw features are
                concatenated with the embedding before the first Linear.
            only_positive_outputs: If True, append a Softplus to force positive
                outputs (useful for count-like targets).
            dropout: Dropout probability between the two Linear layers.
        """
        super().__init__()
        self.concat_original = concat_original_features
        self.num_horizons = num_horizons
        self.num_output_features = num_output_features

        emb_dim = embedding_dim if embedding_dim is not None else hidden_dim
        input_dim = emb_dim + node_input_dim if concat_original_features else emb_dim
        output_dim = num_horizons * num_output_features

        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        ]
        if only_positive_outputs:
            layers.append(nn.Softplus())
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        node_embeddings: torch.Tensor,
        original_node_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            node_embeddings: [num_nodes, hidden_dim].
            original_node_features: [num_nodes, node_input_dim] when
                concat_original_features=True; ignored otherwise.

        Returns:
            Predictions [num_nodes, num_horizons, num_output_features].
        """
        if self.concat_original and original_node_features is not None:
            x = torch.cat([original_node_features, node_embeddings], dim=1)
        else:
            x = node_embeddings

        out = self.mlp(x)
        return out.view(-1, self.num_horizons, self.num_output_features)


class LinkPredictionDecoder(nn.Module):
    """
    Decoder for link prediction (region-variant edge existence).
    
    For each (region, variant) pair, concatenates:
    - original_region_features (if concat_original=True)
    - region_embedding
    - variant_embedding  
    - dot_product(region_embedding, variant_embedding)
    - current_edge_exists (binary feature indicating if edge exists at current timestep)
    - original_variant_features (if concat_original=True)
    
    Output: [num_regions, num_variants, num_horizons]
    """
    
    def __init__(
        self,
        hidden_dim: int,
        region_input_dim: int,
        variant_input_dim: int,
        num_horizons: int,
        concat_original_features: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.concat_original = concat_original_features
        self.num_horizons = num_horizons
        
        # Input: [region_emb, variant_emb, dot_product, current_edge_exists] + optionally [region_orig, variant_orig]
        base_dim = 2 * hidden_dim + 2  # +1 for dot product, +1 for current edge existence
        if concat_original_features:
            input_dim = base_dim + region_input_dim + variant_input_dim
        else:
            input_dim = base_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_horizons),
        )
    
    def forward(
        self,
        region_embeddings: torch.Tensor,
        variant_embeddings: torch.Tensor,
        original_region_features: Optional[torch.Tensor] = None,
        original_variant_features: Optional[torch.Tensor] = None,
        current_edge_exists: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_embeddings: [num_regions, hidden_dim]
            variant_embeddings: [num_variants, hidden_dim]
            original_region_features: [num_regions, region_input_dim]
            original_variant_features: [num_variants, variant_input_dim]
            current_edge_exists: [num_regions, num_variants] binary matrix (1 if edge exists, 0 otherwise)
            
        Returns:
            [num_regions, num_variants, num_horizons] logits
        """
        num_regions = region_embeddings.shape[0]
        num_variants = variant_embeddings.shape[0]
        
        # Expand for all pairs: [num_regions, num_variants, dim]
        region_exp = region_embeddings.unsqueeze(1).expand(-1, num_variants, -1)
        variant_exp = variant_embeddings.unsqueeze(0).expand(num_regions, -1, -1)
        
        # Compute dot product for all pairs (embeddings are L2-normalized)
        dot_product = (region_exp * variant_exp).sum(dim=-1, keepdim=True)  # [num_regions, num_variants, 1]
        
        # Add current edge existence as a feature
        if current_edge_exists is None:
            # If not provided, default to zeros (no edges)
            current_edge_exists = torch.zeros(num_regions, num_variants, device=region_embeddings.device)
        edge_exists_feature = current_edge_exists.unsqueeze(-1).float()  # [num_regions, num_variants, 1]
        
        if self.concat_original and original_region_features is not None and original_variant_features is not None:
            region_orig_exp = original_region_features.unsqueeze(1).expand(-1, num_variants, -1)
            variant_orig_exp = original_variant_features.unsqueeze(0).expand(num_regions, -1, -1)
            x = torch.cat([region_orig_exp, region_exp, variant_exp, dot_product, edge_exists_feature, variant_orig_exp], dim=2)
        else:
            x = torch.cat([region_exp, variant_exp, dot_product, edge_exists_feature], dim=2)
        
        # x: [num_regions, num_variants, input_dim]
        out = self.mlp(x)  # [num_regions, num_variants, num_horizons]

        return out


class DotProductLinkDecoder(nn.Module):
    """
    Simple dot product-based decoder for link prediction.
    
    Uses only the dot product of region and variant embeddings to predict
    edge existence. Optionally applies a learnable scaling and bias per horizon.
    
    Output: [num_regions, num_variants, num_horizons]
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_horizons: int,
        use_scaling: bool = True,
    ):
        """
        Args:
            hidden_dim: Dimension of embeddings (not used but kept for API consistency).
            num_horizons: Number of prediction horizons.
            use_scaling: If True, learns a scale and bias per horizon. If False, uses raw dot product.
        """
        super().__init__()
        self.num_horizons = num_horizons
        self.use_scaling = use_scaling
        
        if use_scaling:
            # Learnable scale and bias per horizon
            self.scale = nn.Parameter(torch.ones(num_horizons))
            self.bias = nn.Parameter(torch.zeros(num_horizons))
    
    def forward(
        self,
        region_embeddings: torch.Tensor,
        variant_embeddings: torch.Tensor,
        original_region_features: Optional[torch.Tensor] = None,
        original_variant_features: Optional[torch.Tensor] = None,
        current_edge_exists: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_embeddings: [num_regions, hidden_dim]
            variant_embeddings: [num_variants, hidden_dim]
            original_region_features: Ignored (kept for API consistency)
            original_variant_features: Ignored (kept for API consistency)
            current_edge_exists: Ignored (kept for API consistency - dot product decoder doesn't use this)
            
        Returns:
            [num_regions, num_variants, num_horizons] logits
        """
        num_regions = region_embeddings.shape[0]
        num_variants = variant_embeddings.shape[0]
        
        # Dot product over all pairs: [num_regions, num_variants]
        dot_product = torch.matmul(region_embeddings, variant_embeddings.t())

        # Expand to all horizons: [num_regions, num_variants, num_horizons]
        dot_product = dot_product.unsqueeze(-1).expand(-1, -1, self.num_horizons)

        if self.use_scaling:
            out = dot_product * self.scale + self.bias
        else:
            out = dot_product
        
        return out


class EdgeAttributeDecoder(nn.Module):
    """
    Decoder for edge attribute prediction (region-variant edge features).
    
    Similar to LinkPredictionDecoder but outputs features per edge.
    Output: [num_regions, num_variants, num_horizons, num_features]
    """
    
    def __init__(
        self,
        hidden_dim: int,
        region_input_dim: int,
        variant_input_dim: int,
        num_horizons: int,
        num_output_features: int,
        concat_original_features: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.concat_original = concat_original_features
        self.num_horizons = num_horizons
        self.num_output_features = num_output_features
        
        base_dim = 2 * hidden_dim
        if concat_original_features:
            input_dim = base_dim + region_input_dim + variant_input_dim
        else:
            input_dim = base_dim
        
        output_dim = num_horizons * num_output_features
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(
        self,
        region_embeddings: torch.Tensor,
        variant_embeddings: torch.Tensor,
        original_region_features: Optional[torch.Tensor] = None,
        original_variant_features: Optional[torch.Tensor] = None,
        current_edge_exists: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_embeddings: [num_regions, hidden_dim]
            variant_embeddings: [num_variants, hidden_dim]
            original_region_features: [num_regions, region_input_dim]
            original_variant_features: [num_variants, variant_input_dim]
            current_edge_exists: [num_regions, num_variants] - Ignored (kept for API consistency)
            
        Returns:
            [num_regions, num_variants, num_horizons, num_features]
        """
        num_regions = region_embeddings.shape[0]
        num_variants = variant_embeddings.shape[0]
        
        # Expand for all pairs
        region_exp = region_embeddings.unsqueeze(1).expand(-1, num_variants, -1)
        variant_exp = variant_embeddings.unsqueeze(0).expand(num_regions, -1, -1)
        
        if self.concat_original and original_region_features is not None and original_variant_features is not None:
            region_orig_exp = original_region_features.unsqueeze(1).expand(-1, num_variants, -1)
            variant_orig_exp = original_variant_features.unsqueeze(0).expand(num_regions, -1, -1)
            x = torch.cat([region_orig_exp, region_exp, variant_exp, variant_orig_exp], dim=2)
        else:
            x = torch.cat([region_exp, variant_exp], dim=2)
        
        out = self.mlp(x)  # [num_regions, num_variants, num_horizons * num_features]
        return out.view(num_regions, num_variants, self.num_horizons, self.num_output_features)


class CosineLinkDecoder(nn.Module):
    """
    Link-prediction head built around a bounded cosine similarity.

    Both streams already arrive at the same learned width (the encoder signal:
    wide JK concat for the snapshot model, `hidden_dim` post-LSTM for the temporal
    model), so no per-stream reduction is needed. The region representation is the
    reference width; the variant is projected to the region width with a SINGLE
    linear only when the two head inputs differ (which can only happen because the
    raw-feature concat prepends different region vs variant feature counts). Both
    are L2-normalized, and each (region, variant) pair's edge logit(s) come from an
    MLP over [region, variant, cosine].

    Output: [num_regions, num_variants, num_horizons] logits.
    """

    def __init__(
        self,
        region_in_dim: int,
        variant_in_dim: int,
        hidden_dim: int,
        num_horizons: int,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.num_horizons = num_horizons
        # Region is the reference width; project variant -> region width only when
        # they differ (i.e. the raw-feature concat makes region/variant inputs
        # unequal). Equal widths -> no projection (identity).
        self.variant_proj = (
            nn.Linear(variant_in_dim, region_in_dim)
            if variant_in_dim != region_in_dim else None
        )
        # MLP over [region, variant, cosine] -> per-horizon logit.
        self.mlp = nn.Sequential(
            nn.Linear(2 * region_in_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_horizons),
        )

    def forward(
        self,
        region_repr: torch.Tensor,
        variant_repr: torch.Tensor,
        original_region_features: Optional[torch.Tensor] = None,
        original_variant_features: Optional[torch.Tensor] = None,
        current_edge_exists: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            region_repr: [num_regions, region_in_dim] region representation.
            variant_repr: [num_variants, variant_in_dim] variant representation.
            original_region_features / original_variant_features / current_edge_exists:
                accepted for API parity with the other pair decoders; unused.

        Returns:
            [num_regions, num_variants, num_horizons] logits.
        """
        # Variant -> region width (only when they differ), then L2-normalize both
        # to the unit sphere (region width).
        v = self.variant_proj(variant_repr) if self.variant_proj is not None else variant_repr
        pr = F.normalize(region_repr, p=2, dim=-1)  # [Nr, region_in_dim]
        pv = F.normalize(v, p=2, dim=-1)            # [Nv, region_in_dim]
        num_regions = pr.shape[0]
        num_variants = pv.shape[0]

        # Cosine similarity for every (region, variant) pair (dot of unit vectors).
        cosine = (pr @ pv.t()).unsqueeze(-1)  # [Nr, Nv, 1]
        pr_exp = pr.unsqueeze(1).expand(-1, num_variants, -1)
        pv_exp = pv.unsqueeze(0).expand(num_regions, -1, -1)
        x = torch.cat([pr_exp, pv_exp, cosine], dim=-1)  # [Nr, Nv, 2*region_in_dim + 1]

        return self.mlp(x)  # [Nr, Nv, num_horizons]

