"""
Default model configurations.

Provides ModelConfig dataclass and default configurations for different model types.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """
    Configuration for model architecture.

    Attributes:
        hidden_dim: Hidden dimension for all layers
        num_layers: Number of graph neural network layers
        concat_original_features: Whether to concatenate original features in decoders
        dropout: Dropout probability for regularization
        window_size: Number of historical graphs for LSTM-based models
        use_l2_norm: VariantGAT/BaseGAT only — L2-normalize embeddings after the encoder.
        paper_head_positive_outputs: BaseGCN / BaseGCN_LSTM only — append a trailing
            ReLU after the paper's fc2 to enforce non-negative outputs (matches
            Panagopoulos et al. 2020). Default True.
        residual_head: Node-prediction only — if True, the model predicts a residual
            on top of the current value (prediction = current_target_value + Δ), so
            persistence is the default. Default False; enabled for case prediction.
            NOTE: pair it with paper_head_positive_outputs=False on BaseGCN so the
            paper head emits a signed Δ (its trailing ReLU would otherwise clamp Δ≥0).
    """
    hidden_dim: int = 64
    num_layers: int = 2
    concat_original_features: bool = True
    dropout: float = 0.5
    window_size: int = 8  # For LSTM-based models
    graph_layer_heads: int = 8  # Attention heads on GATv2 convs (VariantGNN family)
    use_l2_norm: bool = False
    paper_head_positive_outputs: bool = True
    residual_head: bool = False


# Default configs per model type.
DEFAULT_HETERO_GAT_CONFIG = ModelConfig(
    hidden_dim=64,
    num_layers=2,
    concat_original_features=True,
    dropout=0.0,
    use_l2_norm=True,  # bounded-cosine link decoder
)

DEFAULT_MPNN_CONFIG = ModelConfig(
    hidden_dim=64,
    num_layers=2,  # MPNN typically uses fewer layers
    concat_original_features=True,
    dropout=0.0,
)

DEFAULT_LSTM_MPNN_CONFIG = ModelConfig(
    hidden_dim=64,
    num_layers=2,
    concat_original_features=True,
    dropout=0.0,
    window_size=8,
)

# Panagopoulos et al. 2020. concat_original_features=False is informational
# (BaseGCN owns its raw-input skip); dropout 0.5 per the paper.
DEFAULT_BASE_GCN_CONFIG = ModelConfig(
    hidden_dim=64,
    num_layers=2,
    concat_original_features=False,
    dropout=0.5,
)

DEFAULT_BASE_GCN_LSTM_CONFIG = ModelConfig(
    hidden_dim=64,
    num_layers=2,
    concat_original_features=False,
    dropout=0.5,
    window_size=8,
)

# VariantGNN ("Variant Hybrid"): BaseGCN region pipeline + bipartite GATv2 over
# region<->variant with 8 attention heads. No encoder-level L2-norm (the link
# head does its own L2; node heads need raw-scale embeddings).
DEFAULT_VARIANT_GNN_CONFIG = ModelConfig(
    hidden_dim=64,
    num_layers=2,
    concat_original_features=True,
    dropout=0.5,
    graph_layer_heads=8,
)

DEFAULT_VARIANT_GNN_LSTM_CONFIG = ModelConfig(
    hidden_dim=64,
    num_layers=2,
    concat_original_features=True,
    dropout=0.5,
    window_size=8,
    graph_layer_heads=8,
)
