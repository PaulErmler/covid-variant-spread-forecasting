"""
CountyEdgeBuilder class for aggregating edges across different region granularity levels.

The CountyEdgeBuilder takes county-level edge data (neighbourhood, distance, mobility)
and aggregates it to match a region selection that may contain counties, AMRs, RORs, and states.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
from pathlib import Path
import sys

# Add parent directory to path to import config
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from config import (
    MOBILITY_FILTERED_OUTPUT_PATH,
    NEIGHBOURHOOD_EDGES_PATH,
    DISTANCE_EDGES_PATH,
)

from .region_selector import RegionSelector, RegionType


@dataclass
class StaticEdges:
    """Container for static edge data (neighbourhood and distance)."""
    neighbourhood_edges: pd.DataFrame
    distance_edges: pd.DataFrame
    # Column classifications (same for both edge types)
    feature_columns: List[str]  # List of feature column names (weight)
    metadata_columns: List[str]  # List of metadata column names (region codes/types)


@dataclass
class MobilityEdges:
    """Container for mobility edge data."""
    mobility_edges: pd.DataFrame
    feature_columns: List[str]  # List of feature column names (weight)
    metadata_columns: List[str]  # List of metadata column names (region codes/types, day)
    target_columns: List[str]  # List of target column names (empty for mobility edges)


class CountyEdgeBuilder:
    """
    Builder class for aggregating edges from county-level to arbitrary region configurations.
    
    Handles three types of edges:
    - Neighbourhood edges: Static binary edges between neighbouring regions
    - Distance edges: Static distance values between regions
    - Mobility edges: Time-varying mobility flows between regions
    """
    
    def __init__(
        self,
        neighbourhood_edges_path: Optional[Path] = None,
        distance_edges_path: Optional[Path] = None,
        mobility_edges_path: Optional[Path] = None,
    ):
        """
        Initialize the CountyEdgeBuilder.
        
        Args:
            neighbourhood_edges_path: Path to county neighbourhood edge list CSV.
                                      Defaults to data/input/connectedness/county_neighbourship/edge_list.csv
            distance_edges_path: Path to county distance edge list CSV.
                                Defaults to data/input/connectedness/county_distance/edge_list.csv
            mobility_edges_path: Path to filtered mobility edge list CSV.
                               Defaults to data/output/mobility_filtered.csv
        """
        if neighbourhood_edges_path is None:
            neighbourhood_edges_path = NEIGHBOURHOOD_EDGES_PATH
        if distance_edges_path is None:
            distance_edges_path = DISTANCE_EDGES_PATH
        if mobility_edges_path is None:
            mobility_edges_path = MOBILITY_FILTERED_OUTPUT_PATH
        
        self.neighbourhood_df = pd.read_csv(neighbourhood_edges_path)
        self.distance_df = pd.read_csv(distance_edges_path)

        # Large file, but needed for filtering by date
        self.mobility_df = pd.read_csv(mobility_edges_path)

        # Integer county codes for consistent matching
        self.neighbourhood_df['start'] = self.neighbourhood_df['start'].astype(int)
        self.neighbourhood_df['end'] = self.neighbourhood_df['end'].astype(int)
        self.distance_df['start'] = self.distance_df['start'].astype(int)
        self.distance_df['end'] = self.distance_df['end'].astype(int)
        self.mobility_df['start'] = self.mobility_df['start'].astype(int)
        self.mobility_df['end'] = self.mobility_df['end'].astype(int)
    
    def generate_static_edges(
        self, 
        region_config: RegionSelector
    ) -> StaticEdges:
        """
        Generate static edges (neighbourhood and distance) for the given region configuration.
        
        Args:
            region_config: RegionSelector instance with the current region selection.
        
        Returns:
            StaticEdges dataclass containing neighbourhood_edges and distance_edges DataFrames.
        """
        county_mapping = region_config.get_county_mapping()

        county_to_region_start = pd.DataFrame([
            {"county": county, "region_code": region_code, "region_type": region_type}
            for county, (region_code, region_type) in county_mapping.items()
        ])
        county_to_region_end = county_to_region_start.copy()

        neighbourhood_edges = self._generate_neighbourhood_edges(
            county_mapping, county_to_region_start, county_to_region_end
        )
        distance_edges = self._generate_distance_edges(
            county_mapping, county_to_region_start, county_to_region_end
        )

        metadata_cols = ['start_region_code', 'start_region_type',
                        'end_region_code', 'end_region_type']
        feature_cols = ['weight']
        
        return StaticEdges(
            neighbourhood_edges=neighbourhood_edges,
            distance_edges=distance_edges,
            feature_columns=feature_cols,
            metadata_columns=metadata_cols
        )
    
    def _generate_neighbourhood_edges(
        self,
        county_mapping: Dict[int, Tuple[int, RegionType]],
        county_to_region_start: pd.DataFrame,
        county_to_region_end: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate aggregated neighbourhood edges.
        
        Neighbourhood edges are binary (weight = 1) and indicate adjacency.
        """
        valid_counties = set(county_mapping.keys())
        neighbourhood_filtered = self.neighbourhood_df[
            (self.neighbourhood_df['start'].isin(valid_counties)) &
            (self.neighbourhood_df['end'].isin(valid_counties))
        ].copy()
        
        # Map start counties to regions
        neighbourhood_filtered = neighbourhood_filtered.merge(
            county_to_region_start,
            left_on='start',
            right_on='county',
            how='inner'
        )
        neighbourhood_filtered = neighbourhood_filtered.rename(columns={
            'region_code': 'start_region_code',
            'region_type': 'start_region_type'
        })
        
        # Map end counties to regions
        neighbourhood_filtered = neighbourhood_filtered.merge(
            county_to_region_end,
            left_on='end',
            right_on='county',
            how='inner'
        )
        neighbourhood_filtered = neighbourhood_filtered.rename(columns={
            'region_code': 'end_region_code',
            'region_type': 'end_region_type'
        })
        
        # Group by region pairs and keep unique edges (weight = 1)
        neighbourhood_edges = (
            neighbourhood_filtered
            .groupby(['start_region_code', 'start_region_type', 
                     'end_region_code', 'end_region_type'])
            .agg({'weight': 'first'})  # All weights are 1, so just take first
            .reset_index()
        )
        
        neighbourhood_edges['weight'] = 1

        # Self-loops are kept (may be useful)
        return neighbourhood_edges[
            ['start_region_code', 'start_region_type', 
             'end_region_code', 'end_region_type', 'weight']
        ]
    
    def _generate_distance_edges(
        self,
        county_mapping: Dict[int, Tuple[int, RegionType]],
        county_to_region_start: pd.DataFrame,
        county_to_region_end: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate aggregated distance edges.
        
        Distance aggregation rules:
        - County to County: use distance from CSV
        - County to Aggregate: use minimum distance
        - Aggregate to Aggregate: use average distance
        """
        valid_counties = set(county_mapping.keys())
        distance_filtered = self.distance_df[
            (self.distance_df['start'].isin(valid_counties)) &
            (self.distance_df['end'].isin(valid_counties))
        ].copy()
        
        # Map start counties to regions
        distance_filtered = distance_filtered.merge(
            county_to_region_start,
            left_on='start',
            right_on='county',
            how='inner'
        )
        distance_filtered = distance_filtered.rename(columns={
            'region_code': 'start_region_code',
            'region_type': 'start_region_type'
        })
        
        # Map end counties to regions
        distance_filtered = distance_filtered.merge(
            county_to_region_end,
            left_on='end',
            right_on='county',
            how='inner'
        )
        distance_filtered = distance_filtered.rename(columns={
            'region_code': 'end_region_code',
            'region_type': 'end_region_type'
        })
        
        # Calculate both min and mean for each region pair
        distance_agg = (
            distance_filtered
            .groupby(['start_region_code', 'start_region_type', 
                     'end_region_code', 'end_region_type'])
            .agg({
                'weight': ['min', 'mean']
            })
            .reset_index()
        )
        
        distance_agg.columns = [
            'start_region_code', 'start_region_type',
            'end_region_code', 'end_region_type',
            'weight_min', 'weight_mean'
        ]
        
        # Apply conditional logic: use mean for aggregate-to-aggregate, min otherwise
        distance_agg['weight'] = np.where(
            (distance_agg['start_region_type'] != 'county') & 
            (distance_agg['end_region_type'] != 'county'),
            distance_agg['weight_mean'],
            distance_agg['weight_min']
        )
        
        # Remove self-loops (distance from region to itself is not meaningful)
        distance_agg = distance_agg[
            distance_agg['start_region_code'] != distance_agg['end_region_code']
        ].copy()
        
        return distance_agg[
            ['start_region_code', 'start_region_type', 
             'end_region_code', 'end_region_type', 'weight']
        ]
    
    def generate_mobility_edges(
        self, 
        region_config: RegionSelector,
        date: str
    ) -> MobilityEdges:
        """
        Generate mobility edges for a specific date.
        
        Args:
            region_config: RegionSelector instance with the current region selection.
            date: Date string in YYYY-MM-DD format (matching day_idx column in mobility data).
        
        Returns:
            MobilityEdges dataclass containing mobility_edges DataFrame.
        """
        county_mapping = region_config.get_county_mapping()

        mobility_filtered = self.mobility_df[
            self.mobility_df['day_idx'] == date
        ].copy()

        if len(mobility_filtered) == 0:
            metadata_cols = ['start_region_code', 'start_region_type',
                           'end_region_code', 'end_region_type', 'day']
            feature_cols = ['weight']
            return MobilityEdges(
                mobility_edges=pd.DataFrame(columns=metadata_cols + feature_cols),
                feature_columns=feature_cols,
                metadata_columns=metadata_cols,
                target_columns=[]
            )
        
        valid_counties = set(county_mapping.keys())
        mobility_filtered = mobility_filtered[
            (mobility_filtered['start'].isin(valid_counties)) &
            (mobility_filtered['end'].isin(valid_counties))
        ].copy()

        county_to_region_start = pd.DataFrame([
            {"county": county, "region_code": region_code, "region_type": region_type}
            for county, (region_code, region_type) in county_mapping.items()
        ])
        county_to_region_end = county_to_region_start.copy()
        
        # Map start counties to regions
        mobility_filtered = mobility_filtered.merge(
            county_to_region_start,
            left_on='start',
            right_on='county',
            how='inner'
        )
        mobility_filtered = mobility_filtered.rename(columns={
            'region_code': 'start_region_code',
            'region_type': 'start_region_type'
        })
        
        # Map end counties to regions
        mobility_filtered = mobility_filtered.merge(
            county_to_region_end,
            left_on='end',
            right_on='county',
            how='inner'
        )
        mobility_filtered = mobility_filtered.rename(columns={
            'region_code': 'end_region_code',
            'region_type': 'end_region_type'
        })
        
        # Use the WEEKLY mobility level. `weight_7d_sum` is the total flow over the 7
        # calendar days (Mon-Sun) ending on this Sunday, gap-filled per edge — the
        # weekly snapshot the mobility preprocessing now produces (Sundays only).
        weekly_col = 'weight_7d_sum'
        source_col = weekly_col if weekly_col in mobility_filtered.columns else 'weight'

        # Sum the chosen weight across the county pairs that make up each region pair 
        mobility_edges = (
            mobility_filtered
            .groupby(['start_region_code', 'start_region_type',
                     'end_region_code', 'end_region_type'])
            .agg(weight=(source_col, 'sum'))
            .reset_index()
        )
        
        mobility_edges['day'] = date

        metadata_cols = ['start_region_code', 'start_region_type',
                        'end_region_code', 'end_region_type', 'day']
        feature_cols = ['weight']
        target_cols = []  # none for mobility edges
        
        return MobilityEdges(
            mobility_edges=mobility_edges[
                ['start_region_code', 'start_region_type', 
                 'end_region_code', 'end_region_type', 
                 'day', 'weight']
            ],
            feature_columns=feature_cols,
            metadata_columns=metadata_cols,
            target_columns=target_cols
        )

