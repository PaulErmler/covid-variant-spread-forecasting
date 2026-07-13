"""
BaseGCN: port of Panagopoulos et al. 2020 MPNN (arxiv 2009.08388).

Direct translation of the `MPNN` class from
https://github.com/geopanag/pandemic_tgnn/blob/master/code/models.py
into our model framework.

Adaptations vs. the reference repo:
- Multiple region-region edge types ('mobility' / 'distance' / 'neighbourhood'):
  for each layer we run one GCNConv per active edge type and sum the outputs
  before the activation, mirroring the per-edge-type pattern used elsewhere in
  this codebase.
- Lightning hooks (training_step, validation_step, etc.) come from
  AbstractRegionGNN / AbstractGNNModel rather than being implemented here.
- Per-task decoders so the model can drive an arbitrary set of region node
  prediction tasks (the reference repo predicts a single scalar per node).
- The trailing ReLU after `fc2` from the reference repo is configurable via
  `only_positive_outputs` (default True, paper-faithful). Set to False if the
  task allows negative predictions.
"""

from typing import Dict, List

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GCNConv

from .abstract_region_gnn import AbstractRegionGNN
from .components import PaperPredictionHead
from ..tasks import Task
from ..training.trainer import TrainingConfig


class BaseGCN(AbstractRegionGNN):
    """
    MPNN (Panagopoulos et al. 2020) for region node prediction.
    """

    def __init__(
        self,
        tasks: List[Task],
        region_input_indices: List[int],
        training_config: TrainingConfig,
        hidden_dim: int = 64,
        num_layers: int = 2,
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
            hidden_dim: Width of every GCNConv output and of the fc1 projection.
            num_layers: Number of GCN layers (K in the paper). Default 2 matches the paper.
            region_edge_types: Which region-region edge type names to use
                (default: ['mobility']).
            dropout: Dropout probability used between layers and inside the
                prediction head.
            only_positive_outputs: If True (default, paper-faithful), the
                `PaperPredictionHead` appends a trailing ReLU after fc2 to
                clamp outputs to [0, ∞).
        """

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

        # Paper uses plain ReLU (not PReLU). Order is ReLU → BN → Dropout per layer.
        self.relu = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)

        cat_dim = self.region_input_dim + num_layers * hidden_dim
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

    def forward(self, graph: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Args:
            graph: HeteroData snapshot.

        Returns:
            Dict mapping task names to prediction tensors of shape
            [num_regions, num_horizons, num_output_features].
        """
        region_features, edge_index_dict, edge_attr_dict = self._extract_features(graph)

        # No input projection — first GCN takes nfeat directly (paper-faithful).
        collected = [region_features]
        x = region_features

        # K GCN layers (paper: K=2 by default).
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

                # Paper activation order: GCN -> ReLU -> BN -> Dropout (ReLU before BN).
                out = gcn(x, edge_index, edge_weight=edge_weight)
                out = self.dropout_layer(bn(self.relu(out)))
                layer_outputs.append(out)

            # Sum outputs across edge types into a single H_k.
            if layer_outputs:
                x = torch.stack(layer_outputs, dim=0).sum(dim=0)
            collected.append(x)

        # Horizontal concat: H = [H_0, H_1, ..., H_K]   shape [N, F_r + K*H]
        cat = torch.cat(collected, dim=-1)

        predictions = {task.name: self.decoders[task.name](cat) for task in self.tasks}
        # Optional residual head: prediction = current_value + Δ (persistence default).
        return self._apply_residual_head(predictions, graph)
