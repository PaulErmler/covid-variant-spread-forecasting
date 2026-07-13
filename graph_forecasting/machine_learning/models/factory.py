"""
Model factory for creating model instances.

Dispatch table maps a `model_type` string to a concrete model constructor.
"""

from typing import List
import pytorch_lightning as pl

from ..tasks import Task
from ..experiments.defaults import ModelConfig
from ..training.trainer import TrainingConfig


def create_model(
    model_type: str,
    tasks: List[Task],
    region_input_indices: List[int],
    variant_input_indices: List[int],
    edge_input_indices: List[int],
    model_config: ModelConfig,
    training_config: TrainingConfig,
) -> pl.LightningModule:
    """
    Create model instance based on type string.

    Supported model types:
        - "BaseGCN"            (Panagopoulos et al. 2020, region only)
        - "BaseGCN_LSTM"       (temporal BaseGCN, paper-faithful)
        - "VariantGNN"         (heterogeneous multi-task)
        - "VariantGNN_LSTM"    (temporal VariantGNN)
        - "LastModel"          (persistence baseline)
    """
    canonical_type = model_type

    if canonical_type == "BaseGCN":
        from .base_gcn import BaseGCN
        # concat_original_features omitted — BaseGCN owns its raw-input skip.
        return BaseGCN(
            tasks=tasks,
            region_input_indices=region_input_indices,
            training_config=training_config,
            hidden_dim=model_config.hidden_dim,
            num_layers=model_config.num_layers,
            dropout=model_config.dropout,
            only_positive_outputs=getattr(model_config, 'paper_head_positive_outputs', True),
            residual_head=model_config.residual_head,
        )

    elif canonical_type == "VariantGNN":
        from .variant_gnn import VariantGNN
        return VariantGNN(
            tasks=tasks,
            region_input_indices=region_input_indices,
            variant_input_indices=variant_input_indices,
            edge_input_indices=edge_input_indices,
            training_config=training_config,
            hidden_dim=model_config.hidden_dim,
            num_gat_layers=model_config.num_layers,
            graph_layer_heads=getattr(model_config, 'graph_layer_heads', 8),
            concat_original_features=model_config.concat_original_features,
            dropout=model_config.dropout,
            use_l2_norm=getattr(model_config, 'use_l2_norm', False),
            residual_head=model_config.residual_head,
        )

    elif canonical_type == "BaseGCN_LSTM":
        from .base_gcn_lstm import BaseGCN_LSTM
        # BaseGCN_LSTM owns its feature-history skip (not a decoder concat).
        return BaseGCN_LSTM(
            tasks=tasks,
            region_input_indices=region_input_indices,
            training_config=training_config,
            hidden_dim=model_config.hidden_dim,
            num_layers=model_config.num_layers,
            window_size=getattr(model_config, 'window_size', 8),
            dropout=model_config.dropout,
            only_positive_outputs=getattr(model_config, 'paper_head_positive_outputs', True),
            residual_head=model_config.residual_head,
        )

    elif canonical_type == "VariantGNN_LSTM":
        from .variant_gnn_lstm import VariantGNN_LSTM
        return VariantGNN_LSTM(
            tasks=tasks,
            region_input_indices=region_input_indices,
            variant_input_indices=variant_input_indices,
            edge_input_indices=edge_input_indices,
            training_config=training_config,
            hidden_dim=model_config.hidden_dim,
            num_gat_layers=model_config.num_layers,
            window_size=getattr(model_config, 'window_size', 8),
            graph_layer_heads=getattr(model_config, 'graph_layer_heads', 8),
            concat_original_features=model_config.concat_original_features,
            dropout=model_config.dropout,
            use_l2_norm=getattr(model_config, 'use_l2_norm', False),
            residual_head=model_config.residual_head,
        )

    elif canonical_type == "LastModel":
        from .persistence import LastModel
        return LastModel(tasks=tasks)

    elif canonical_type in {"GAT", "HeteroMPNN_LSTM"}:
        raise NotImplementedError(f"Model type {canonical_type!r} not yet implemented in factory")

    else:
        raise ValueError(
            f"Unknown model type: {model_type!r}. Supported: BaseGCN, BaseGCN_LSTM, "
            "VariantGNN, VariantGNN_LSTM, LastModel."
        )
