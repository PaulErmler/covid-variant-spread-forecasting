"""
Feature selection for experiments.

Defines named feature sets and provides utilities for resolving
feature set names to indices based on graph metadata.
"""

from typing import List, Tuple, Dict
from torch_geometric.data import HeteroData

from .defaults import FeatureConfig


# Region feature sets
REGION_FEATURE_SETS: Dict[str, List[str]] = {
    "basic_infection": [
        "newly_infected_7d_sum_norm",
        "newly_infected_7d_sum_norm_minus_7",
        "newly_infected_7d_sum_norm_minus_14",
        "newly_infected_7d_sum_norm_minus_21",
        "newly_infected_7d_sum_norm_minus_28",
        "newly_infected_7d_sum_norm_minus_35",
        "newly_infected_7d_sum_norm_minus_42",
        "newly_infected_7d_sum_norm_minus_49",
        "newly_infected_7d_sum_norm_minus_56",
    ],
    "infection_with_temporal": [
        "newly_infected_7d_sum_norm",
        "newly_infected_7d_sum_norm_minus_7",
        "newly_infected_7d_sum_norm_minus_14",
        "newly_infected_7d_sum_norm_minus_21",
        "newly_infected_7d_sum_norm_minus_28",
        "newly_infected_7d_sum_norm_minus_35",
        "newly_infected_7d_sum_norm_minus_42",
        "newly_infected_7d_sum_norm_minus_49",
        "newly_infected_7d_sum_norm_minus_56",
        "sin_month",
        "cos_month",
        "sin_week",
        "cos_week",
        "mobility_outflux",
        "mobility_influx",
        # "total_devices_today_x",
        # "total_devices_today_y",
        # "longitude",
        # "latitude",
        "hospitalisations_7d_sum_norm",
        # 7-day means: raw daily contact_index has a strong weekday cycle (most of
        # its variance is within-week), so the Sunday-sampled weekly graph would see
        # a biased slice; the 7d mean averages the cycle out. immunity_index barely
        # moves day-to-day, so its mean is ~equal to raw.
        "contact_index_7d_mean",
        "immunity_index_7d_mean",
    ],
    "all": [],  # Empty list = use all available features
}

# infection_with_temporal + static geo / size and (7d-mean) temperature features.
# Static per region: longitude, latitude, total population.
# Temperature uses the 7d means (consistent with the weekly Sunday snapshot). The
# region_feature_probe compares this against `infection_with_temporal` to check the
# extra features don't hinder learning.
REGION_FEATURE_SETS["infection_with_temporal_geo"] = REGION_FEATURE_SETS["infection_with_temporal"] + [
    "longitude",
    "latitude",
    "total_pop",
    "temperature_min_7d_mean",
    "temperature_max_7d_mean",
    "temperature_mean_7d_mean",
]

# Case-scaled proportion: variant proportion scaled by the region's normalised
# newly-infected 
CASE_SCALED_PROPORTION = "newly_infected_7d_sum_norm_variant_proportion_scaled"

# Variant feature sets
VARIANT_FEATURE_SETS: Dict[str, List[str]] = {
    "all": [],  # Use all available features
    "basic": ["proportion", "prevalence", "count"],
    # 3 current-value proportion signals, no lags.
    "minimal": ["proportion", CASE_SCALED_PROPORTION, "proportion_logit"],
}

# Edge feature sets
EDGE_FEATURE_SETS: Dict[str, List[str]] = {
    "none": [],
    "proportion": ["proportion"],
    "all": [],  # Empty list = use every variant-edge column on the graph
    # Same 3 current-value proportion signals as the "minimal" variant-node set, no lags.
    "minimal": ["proportion", "proportion_logit", CASE_SCALED_PROPORTION],
    # 53 edge-only features. Excludes the 13 columns that also appear on the
    # variant node (`max_*`, `time_since_max_*` for 6 metrics + `age_of_variant`)
    # so the model doesn't see the same signal twice.
    "edge_specific": [
        # proportion (current + 8 lags)
        "proportion",
        *[f"proportion_minus_{i}" for i in range(1, 9)],
        # proportion logit (current + 8 lags)
        "proportion_logit",
        *[f"proportion_logit_minus_{i}" for i in range(1, 9)],
        # prevalence (current + 8 lags)
        "prevalence",
        *[f"prevalence_minus_{i}" for i in range(1, 9)],
        # region<->variant case count (lags only)
        *[f"region_variant_count_minus_{i}" for i in range(1, 9)],
        # scaled newly-infected raw (current + 8 lags)
        "newly_infected_7d_sum_variant_proportion_scaled",
        *[f"newly_infected_7d_sum_variant_proportion_scaled_minus_{i}" for i in range(1, 9)],
        # scaled newly-infected normalized (current + 8 lags)
        "newly_infected_7d_sum_norm_variant_proportion_scaled",
        *[f"newly_infected_7d_sum_norm_variant_proportion_scaled_minus_{i}" for i in range(1, 9)],
    ],
}


def resolve_feature_indices(
    feature_config: FeatureConfig,
    graph: HeteroData
) -> Tuple[List[int], List[int], List[int]]:
    """
    Convert feature set names to indices based on graph metadata.
    
    Args:
        feature_config: FeatureConfig specifying which features to use
        graph: Sample graph containing feature column metadata
        
    Returns:
        Tuple of (region_indices, variant_indices, edge_indices)
        
    Raises:
        ValueError: If feature set name is unknown or features not found in graph
    """
    if not hasattr(graph, 'region_feature_columns'):
        raise ValueError("Graph does not have 'region_feature_columns' attribute")
    if not hasattr(graph, 'variant_feature_columns'):
        raise ValueError("Graph does not have 'variant_feature_columns' attribute")
    if not hasattr(graph, 'variant_edge_feature_columns'):
        raise ValueError("Graph does not have 'variant_edge_feature_columns' attribute")
    
    region_columns = graph.region_feature_columns
    variant_columns = graph.variant_feature_columns
    edge_columns = graph.variant_edge_feature_columns
    
    region_indices = _resolve_indices(
        feature_config.region_feature_set,
        REGION_FEATURE_SETS,
        region_columns,
        "region"
    )

    variant_indices = _resolve_indices(
        feature_config.variant_feature_set,
        VARIANT_FEATURE_SETS,
        variant_columns,
        "variant"
    )

    edge_indices = _resolve_indices(
        feature_config.edge_feature_set,
        EDGE_FEATURE_SETS,
        edge_columns,
        "edge"
    )
    
    return region_indices, variant_indices, edge_indices


def _resolve_indices(
    feature_set_name: str,
    feature_sets: Dict[str, List[str]],
    available_columns: List[str],
    feature_type: str
) -> List[int]:
    """
    Resolve a feature set name to indices.
    
    Args:
        feature_set_name: Name of the feature set
        feature_sets: Dictionary mapping names to feature lists
        available_columns: Available column names in graph
        feature_type: Type name for error messages ("region", "variant", "edge")
        
    Returns:
        List of feature indices
        
    Raises:
        ValueError: If feature set name is unknown or features not found
    """
    if feature_set_name not in feature_sets:
        raise ValueError(
            f"Unknown {feature_type} feature set: {feature_set_name}. "
            f"Available: {list(feature_sets.keys())}"
        )
    
    feature_names = feature_sets[feature_set_name]

    # Empty list = use all available features.
    if not feature_names:
        print(f"  Using all available {feature_type} features ({len(available_columns)} total)")
        return list(range(len(available_columns)))

    indices = []
    missing = []
    for name in feature_names:
        if name in available_columns:
            indices.append(available_columns.index(name))
        else:
            missing.append(name)
    
    if missing:
        raise ValueError(
            f"{feature_type.capitalize()} features not found: {missing}. "
            f"Available: {available_columns[:20]}..."
        )
    
    print(f"  Selected {len(indices)} {feature_type} features from set '{feature_set_name}'")
    return indices


def get_feature_set_info() -> str:
    """
    Get information about available feature sets.
    
    Returns:
        String describing all available feature sets
    """
    info_lines = ["Available Feature Sets:", ""]
    
    info_lines.append("Region Features:")
    for name, features in REGION_FEATURE_SETS.items():
        if features:
            info_lines.append(f"  {name}: {len(features)} features")
        else:
            info_lines.append(f"  {name}: all available")
    
    info_lines.append("\nVariant Features:")
    for name, features in VARIANT_FEATURE_SETS.items():
        if features:
            info_lines.append(f"  {name}: {len(features)} features")
        else:
            info_lines.append(f"  {name}: all available")
    
    info_lines.append("\nEdge Features:")
    for name, features in EDGE_FEATURE_SETS.items():
        if features:
            info_lines.append(f"  {name}: {len(features)} features")
        else:
            info_lines.append(f"  {name}: none")
    
    return "\n".join(info_lines)

