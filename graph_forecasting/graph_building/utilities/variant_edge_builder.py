"""
VariantEdgeBuilder class for generating edges between regions and variants.

The VariantEdgeBuilder loads variant feature data from CSV files and generates edges
between regions and variants based on variant presence data for a given date.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import sys

# Add parent directory to path to import config
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from config import (
    VARIANT_FEATURES_LAGGED_PATH,
    COUNTY_FEATURES_FILENAME,
    AMR_FEATURES_FILENAME,
    ROR_FEATURES_FILENAME,
    STATE_FEATURES_FILENAME,
    VARIANT_EDGE_MIN_MAX_MOVING_COUNT,
    VARIANT_EDGE_MIN_MAX_PROPORTION,
    VARIANT_EDGE_MIN_REGION_VARIANT_COUNT,
    DOMINANT_LOCAL_PROPORTION_THRESHOLD,
)

from .region_selector import RegionSelector, RegionType
from .feature_utils import get_target_sunday, classify_columns
from typing import List
from config import VARIANT_METADATA_COLUMNS


@dataclass
class VariantEdges:
    """Container for variant edge data."""
    variant_edges: pd.DataFrame
    feature_columns: List[str]  # List of feature column names
    metadata_columns: List[str]  # List of metadata column names
    target_columns: List[str]  # List of target column names


class VariantEdgeBuilder:
    """
    Builder class for generating edges between regions and variants.
    
    Loads variant feature data from CSV files (county, amr, ror, state levels) and
    generates edges based on variant presence for a given date and region configuration.
    Excludes country level data.
    """
    
    def __init__(
        self,
        county_features_path: Optional[Path] = None,
        amr_features_path: Optional[Path] = None,
        ror_features_path: Optional[Path] = None,
        state_features_path: Optional[Path] = None,
        min_max_moving_count: int = VARIANT_EDGE_MIN_MAX_MOVING_COUNT,
        min_max_proportion: float = VARIANT_EDGE_MIN_MAX_PROPORTION,
        min_region_variant_count: int = VARIANT_EDGE_MIN_REGION_VARIANT_COUNT,
        dominant_proportion_threshold: float = DOMINANT_LOCAL_PROPORTION_THRESHOLD,
    ):
        """
        Initialize the VariantEdgeBuilder.
        
        Args:
            county_features_path: Path to county variant features CSV.
                                 Defaults to data/output/variant_features_lagged/county_features.csv
            amr_features_path: Path to AMR variant features CSV.
                              Defaults to data/output/variant_features_lagged/amr_features.csv
            ror_features_path: Path to ROR variant features CSV.
                              Defaults to data/output/variant_features_lagged/ror_features.csv
            state_features_path: Path to state variant features CSV.
                                Defaults to data/output/variant_features_lagged/state_features.csv
            min_max_moving_count: Minimum max_moving_count for edge inclusion.
                                 Edges with max_moving_count >= this value are included.
            min_max_proportion: Minimum max_proportion for edge inclusion (when combined with moving_count).
                               Edges with max_proportion >= this value AND moving_count >= min_moving_count are included.
            min_moving_count: Minimum moving_count required when using max_proportion threshold.
            dominant_proportion_threshold: Threshold for is_dominant_local edge attribute.
                                          Edges with proportion > this value are marked as dominant.
        """
        self.min_max_moving_count = min_max_moving_count
        self.min_max_proportion = min_max_proportion
        self.min_region_variant_count = min_region_variant_count
        self.dominant_proportion_threshold = dominant_proportion_threshold
        if county_features_path is None:
            county_features_path = VARIANT_FEATURES_LAGGED_PATH / COUNTY_FEATURES_FILENAME
        if amr_features_path is None:
            amr_features_path = VARIANT_FEATURES_LAGGED_PATH / AMR_FEATURES_FILENAME
        if ror_features_path is None:
            ror_features_path = VARIANT_FEATURES_LAGGED_PATH / ROR_FEATURES_FILENAME
        if state_features_path is None:
            state_features_path = VARIANT_FEATURES_LAGGED_PATH / STATE_FEATURES_FILENAME
        
        # Load variant feature data for all region levels (excluding country level)
        variant_dataframes = []
        
        if county_features_path.exists():
            county_df = pd.read_csv(county_features_path)
            variant_dataframes.append(county_df)
        else:
            raise FileNotFoundError(f"County variant features file not found: {county_features_path}")
        
        if amr_features_path.exists():
            amr_df = pd.read_csv(amr_features_path)
            variant_dataframes.append(amr_df)
        else:
            raise FileNotFoundError(f"AMR variant features file not found: {amr_features_path}")
        
        if ror_features_path.exists():
            ror_df = pd.read_csv(ror_features_path)
            variant_dataframes.append(ror_df)
        else:
            raise FileNotFoundError(f"ROR variant features file not found: {ror_features_path}")
        
        if state_features_path.exists():
            state_df = pd.read_csv(state_features_path)
            variant_dataframes.append(state_df)
        else:
            raise FileNotFoundError(f"State variant features file not found: {state_features_path}")
        
        self.variant_df = pd.concat(variant_dataframes, ignore_index=True)

        # datetime enables efficient date filtering
        self.variant_df['date'] = pd.to_datetime(self.variant_df['date'])

        # Variant features are weekly; shift Monday dates to the Sunday of that week
        self.variant_df['date'] = self.variant_df['date'] + pd.Timedelta(days=6)

        # Integer codes for consistent matching
        self.variant_df['region'] = self.variant_df['region'].astype(int)
    
    def generate_variant_edges(
        self, 
        region_config: RegionSelector,
        date: str
    ) -> VariantEdges:
        """
        Generate variant edges for a specific date.
        
        Variant features are weekly and always come in on Sundays. The function returns
        the latest available week's data:
        - If the given date is Sunday, return that week's data
        - If the given date is Monday-Saturday, return the previous week's data (the Sunday that just passed)
        
        Args:
            region_config: RegionSelector instance with the current region selection.
            date: Date string in YYYY-MM-DD format.
        
        Returns:
            VariantEdges dataclass containing variant_edges DataFrame with columns:
            region_code, region_type, variant, date, metadata columns, and all feature columns from CSV.
        """
        selected_regions = region_config.get_selected_regions()
        target_sunday = get_target_sunday(date)

        variant_filtered = self.variant_df[
            self.variant_df['date'] == target_sunday
        ].copy()
        
        
        if len(variant_filtered) == 0:
            # Empty result with the correct output structure
            core_cols = ['region_code', 'region_type', 'variant', 'date']
            all_cols = [col for col in self.variant_df.columns
                       if col not in ['region', 'region_level', 'lineage']]
            feature_cols, metadata_cols, target_cols = classify_columns(
                all_cols,
                VARIANT_METADATA_COLUMNS,
                self.variant_df
            )
            # 'date' is a core column, not metadata
            metadata_cols = [col for col in metadata_cols if col != 'date']
            metadata_cols_final = ['region_name'] + [col for col in metadata_cols if col != 'region_name']
            
            return VariantEdges(
                variant_edges=pd.DataFrame(columns=core_cols + metadata_cols_final + feature_cols + target_cols),
                feature_columns=feature_cols,
                metadata_columns=metadata_cols_final,
                target_columns=target_cols
            )
        
        variant_edges_list = []

        for region_type, region_codes in selected_regions.items():
            if not region_codes:
                continue

            region_mask = (
                (variant_filtered['region_level'] == region_type) &
                (variant_filtered['region'].isin(region_codes))
            )
            
            region_variants = variant_filtered[region_mask].copy()
            
            if len(region_variants) > 0:
                region_variants = region_variants.rename(columns={
                    'region': 'region_code',
                    'region_level': 'region_type',
                    'lineage': 'variant',
                })

                # Date as string (YYYY-MM-DD)
                region_variants['date'] = region_variants['date'].dt.strftime('%Y-%m-%d')
                
                variant_edges_list.append(region_variants)
        
        if not variant_edges_list:
            # Empty result with the correct output structure
            core_cols = ['region_code', 'region_type', 'variant', 'date']
            all_cols = [col for col in self.variant_df.columns
                       if col not in ['region', 'region_level', 'lineage']]
            feature_cols, metadata_cols, target_cols = classify_columns(
                all_cols,
                VARIANT_METADATA_COLUMNS,
                self.variant_df
            )
            # 'date' is a core column, not metadata
            metadata_cols = [col for col in metadata_cols if col != 'date']
            metadata_cols_final = ['region_name'] + [col for col in metadata_cols if col != 'region_name']
            
            return VariantEdges(
                variant_edges=pd.DataFrame(columns=core_cols + metadata_cols_final + feature_cols + target_cols),
                feature_columns=feature_cols,
                metadata_columns=metadata_cols_final,
                target_columns=target_cols
            )
        
        variant_edges = pd.concat(variant_edges_list, ignore_index=True)

        # Keep an edge iff the variant's peak rolling count reaches the threshold
        # (moving_max_moving_count >= min_max_moving_count). No-filter mode uses
        # -1.0 so every edge passes. min_region_variant_count and min_max_proportion
        # are unused by the filter (kept on the constructor for compatibility).
        filter_mask = variant_edges['moving_max_moving_count'] >= self.min_max_moving_count
        variant_edges = variant_edges[filter_mask].copy()
        
        assert len(variant_edges) > 0, "No variant edges found after filtering"

        variant_edges['is_dominant_local'] = (
            variant_edges['proportion'] > self.dominant_proportion_threshold
        ).astype(float)
        
   
        core_cols = ['region_code', 'region_type', 'variant', 'date']
        all_cols = [col for col in variant_edges.columns if col not in core_cols]

        # region_code, region_type, variant, date are core columns, not metadata
        edge_metadata_cols = VARIANT_METADATA_COLUMNS.copy()
        edge_metadata_cols.add('region_name')  # Keep region_name as metadata
        edge_metadata_cols.discard('region')  # Renamed to region_code (core)
        edge_metadata_cols.discard('region_level')  # Renamed to region_type (core)
        edge_metadata_cols.discard('lineage')  # Renamed to variant (core)
        edge_metadata_cols.discard('date')  # In core columns
        
        feature_cols, metadata_cols, target_cols = classify_columns(
            all_cols,
            edge_metadata_cols,
            variant_edges
        )

        # Order: core, metadata, features, targets
        column_order = core_cols + metadata_cols + feature_cols + target_cols
        column_order = [col for col in column_order if col in variant_edges.columns]
        
        variant_edges = variant_edges[column_order]
        
        return VariantEdges(
            variant_edges=variant_edges,
            feature_columns=feature_cols,
            metadata_columns=metadata_cols,
            target_columns=target_cols
        )
