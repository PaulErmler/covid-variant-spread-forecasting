"""
Default feature selection configurations.

Provides FeatureConfig dataclass for specifying which features to use.
"""

from dataclasses import dataclass


@dataclass
class FeatureConfig:
    """
    Configuration for feature selection.
    
    Attributes:
        region_feature_set: Named feature set for region nodes
        variant_feature_set: Named feature set for variant nodes
        edge_feature_set: Named feature set for edges
    
    Available feature sets are defined in experiments/features.py.
    """
    region_feature_set: str = "infection_with_temporal"
    variant_feature_set: str = "all"
    edge_feature_set: str = "none"


DEFAULT_FEATURE_CONFIG = FeatureConfig()

