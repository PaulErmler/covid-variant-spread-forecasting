"""
Experiment registry.

Two comparison studies only:
- Case prediction (region cases): basegcn / basegcn_lstm / variantgnn /
  variantgnn_lstm + persistence — residual/delta head, raw target.
- Spread (region<->variant link prediction): variantgnn / variantgnn_lstm +
  persistence.

One ExperimentConfig per (model, horizon). The analyses in `analysis_registry`
group these and set the per-model run counts.
"""

import os
from dataclasses import replace
from typing import List, Dict, Tuple

from .config import ExperimentConfig
from .constants import HORIZONS
from .defaults import (
    FeatureConfig,
    DEFAULT_HETERO_GAT_CONFIG,
    DEFAULT_BASE_GCN_CONFIG,
    DEFAULT_BASE_GCN_LSTM_CONFIG,
    DEFAULT_VARIANT_GNN_CONFIG,
    DEFAULT_VARIANT_GNN_LSTM_CONFIG,
    DEFAULT_LINK_PREDICTION_TASK,
    DEFAULT_REGION_PREDICTION_TASK,
    DEFAULT_ML_CONFIG,
    DEFAULT_CV_CONFIG,
)

# Shared by every experiment: the variant models use variant + edge features; the
# region-only GNNs ignore them.
THESIS_FEATURE_CONFIG = FeatureConfig(
    region_feature_set="infection_with_temporal_geo",
    variant_feature_set="all",
    edge_feature_set="edge_specific",
)

# Minimal variant ablation: 3 current-value proportion signals on the variant node
# and the edge (no lags). Region features unchanged.
MINIMAL_FEATURE_CONFIG = replace(
    THESIS_FEATURE_CONFIG,
    variant_feature_set="minimal",
    edge_feature_set="minimal",
)

# Largest set: every variant-edge column (edge="all", 66 cols) instead of the
# de-duplicated edge_specific (53). Re-includes the 13 columns that also live on
# the variant node (max_* / time_since_max_* for 6 metrics + age_of_variant), so
# the model sees all variant features again on both node and edge. Region unchanged.
ALL_FEATURE_CONFIG = replace(
    THESIS_FEATURE_CONFIG,
    variant_feature_set="all",
    edge_feature_set="all",
)

#   COVID_VARIANT_FEATURES=minimal  -> the 3-signal minimal set
#   COVID_VARIANT_FEATURES=full     -> the full thesis set (default)
#   COVID_VARIANT_FEATURES=all      -> every variant-edge column (largest set)
_FEATURE_CONFIGS = {
    "full": THESIS_FEATURE_CONFIG,
    "minimal": MINIMAL_FEATURE_CONFIG,
    "all": ALL_FEATURE_CONFIG,
}
ACTIVE_FEATURE_CONFIG = _FEATURE_CONFIGS[os.environ.get("COVID_VARIANT_FEATURES", "full")]

# key -> (model_type, model_config). Case prediction uses the residual head;
# BaseGCN also needs paper_head_positive_outputs=False for a signed Δ.
CASE_MODELS: Dict[str, Tuple[str, object]] = {
    "basegcn":         ("BaseGCN",         replace(DEFAULT_BASE_GCN_CONFIG, residual_head=True, paper_head_positive_outputs=False)),
    "basegcn_lstm":    ("BaseGCN_LSTM",    replace(DEFAULT_BASE_GCN_LSTM_CONFIG, residual_head=True, paper_head_positive_outputs=False)),
    "variantgnn":      ("VariantGNN",      replace(DEFAULT_VARIANT_GNN_CONFIG, residual_head=True)),
    "variantgnn_lstm": ("VariantGNN_LSTM", replace(DEFAULT_VARIANT_GNN_LSTM_CONFIG, residual_head=True)),
    # Same configs, but *_no_filter routes to the unfiltered graph at submit time.
    "variantgnn_no_filter":      ("VariantGNN",      replace(DEFAULT_VARIANT_GNN_CONFIG, residual_head=True)),
    "variantgnn_lstm_no_filter": ("VariantGNN_LSTM", replace(DEFAULT_VARIANT_GNN_LSTM_CONFIG, residual_head=True)),
    "persistence":     ("LastModel",       DEFAULT_HETERO_GAT_CONFIG),
}

# Spread = region<->variant link prediction (binary edges; no residual head).
# *_no_filter keys reuse the same configs but route to the unfiltered graph at submit time.
LINK_MODELS: Dict[str, Tuple[str, object]] = {
    "variantgnn":                ("VariantGNN",      DEFAULT_VARIANT_GNN_CONFIG),
    "variantgnn_lstm":           ("VariantGNN_LSTM", DEFAULT_VARIANT_GNN_LSTM_CONFIG),
    "variantgnn_no_filter":      ("VariantGNN",      DEFAULT_VARIANT_GNN_CONFIG),
    "variantgnn_lstm_no_filter": ("VariantGNN_LSTM", DEFAULT_VARIANT_GNN_LSTM_CONFIG),
    "persistence":               ("LastModel",       DEFAULT_HETERO_GAT_CONFIG),
    "persistence_no_filter":     ("LastModel",       DEFAULT_HETERO_GAT_CONFIG),
}


def _make_experiment(name, model_type, model_config, tasks, description) -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        model_type=model_type,
        model_config=model_config,
        task_configs=list(tasks),
        ml_config=DEFAULT_ML_CONFIG,
        feature_config=ACTIVE_FEATURE_CONFIG,
        cv_config=DEFAULT_CV_CONFIG,
        description=description,
    )


def _case_task(horizon: int):
    """Region case prediction at one horizon (raw target)."""
    return replace(DEFAULT_REGION_PREDICTION_TASK, horizons=[horizon])


def _link_task(horizon: int):
    """Region<->variant link (spread) prediction at one horizon."""
    return replace(DEFAULT_LINK_PREDICTION_TASK, horizons=[horizon])


# Experiment naming:
#   case_<key>_h<H>          -> region case prediction (residual head, raw target)
#   variant_link_<key>_h<H>  -> region<->variant link (spread) prediction
EXPERIMENTS: Dict[str, ExperimentConfig] = {
    **{
        f"case_{key}_h{h}": _make_experiment(
            name=f"case_{key}_h{h}",
            model_type=model_type,
            model_config=model_config,
            tasks=[_case_task(h)],
            description=f"Case prediction ({model_type}, h{h})",
        )
        for key, (model_type, model_config) in CASE_MODELS.items()
        for h in HORIZONS
    },
    **{
        f"variant_link_{key}_h{h}": _make_experiment(
            name=f"variant_link_{key}_h{h}",
            model_type=model_type,
            model_config=model_config,
            tasks=[_link_task(h)],
            description=f"Variant spread / link prediction ({model_type}, h{h})",
        )
        for key, (model_type, model_config) in LINK_MODELS.items()
        for h in HORIZONS
    },
}


def get_experiment(name: str) -> ExperimentConfig:
    """Get experiment configuration by name."""
    if name not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment: '{name}'. "
            f"Available experiments: {list(EXPERIMENTS.keys())}"
        )
    return EXPERIMENTS[name]


def list_experiments() -> List[str]:
    """List all available experiment names."""
    return list(EXPERIMENTS.keys())


def print_experiment_info(name: str = None) -> None:
    """Print information about a single experiment or every experiment."""
    if name is not None:
        c = get_experiment(name)
        print(f"\nExperiment: {c.name}")
        print(f"  Model: {c.model_type}")
        print(f"  Description: {c.description}")
        print(f"  Tasks: {[t.name for t in c.task_configs]}")
        print(f"  Horizons: {[t.horizons for t in c.task_configs]}")
        print(f"  Model config: hidden_dim={c.model_config.hidden_dim}, "
              f"num_layers={c.model_config.num_layers}")
        print(f"  ML config: lr={c.ml_config.learning_rate}, max_epochs={c.ml_config.max_epochs}")
    else:
        print("\nAvailable Experiments:")
        for exp_name in list_experiments():
            c = get_experiment(exp_name)
            print(f"\n{exp_name}:")
            print(f"  {c.description}")
            print(f"  Model: {c.model_type}, Tasks: {len(c.task_configs)}")
