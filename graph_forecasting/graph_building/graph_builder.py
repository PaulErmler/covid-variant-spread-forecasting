"""
GraphBuilder class for building daily graphs from aggregated COVID-19 data.

The GraphBuilder uses RegionSelector to manage region selection and builds
heterogeneous graphs using PyTorch Geometric's HeteroData.
"""

import torch
import numpy as np
import pandas as pd
from torch_geometric.data import HeteroData
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import sys

# Add parent directory to path to import config
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from config import (
    VARIANT_DATA_START_DATE, VARIANT_DATA_END_DATE,
    GRAPH_START_DATE, GRAPH_END_DATE,
    # GRAPH_HOLDOUT_DATE,  # DEPRECATED: Now using phase-based holdout
    PHASES_CSV_PATH, HOLDOUT_PHASE,
    GRAPHS_OUTPUT_PATH, DAILY_GRAPHS_PATH, WEEKLY_GRAPHS_PATH,
    NODE_TYPE_REGION, NODE_TYPE_VARIANT,
    EDGE_TYPE_MOBILITY, EDGE_TYPE_DISTANCE, EDGE_TYPE_NEIGHBOURHOOD,
    EDGE_TYPE_REGION_HAS_VARIANT, EDGE_TYPE_VARIANT_IN_REGION,
    DAILY_HISTORY_DAYS, WEEKLY_HISTORY_WEEKS,
    DAILY_PREDICTION_HORIZONS, WEEKLY_PREDICTION_HORIZONS,
    DEFAULT_VARIANT_LOGIT_VALUE, DEFAULT_VARIANT_NUMERIC_VALUE,
)

from graph_building.utilities.region_selector import RegionSelector, RegionType
from graph_building.utilities.county_edge_builder import CountyEdgeBuilder
from graph_building.utilities.variant_edge_builder import VariantEdgeBuilder
from graph_building.utilities.region_feature_builder import RegionFeatureBuilder
from graph_building.utilities.variant_feature_builder import VariantFeatureBuilder
from graph_building.utilities.date_utils import generate_weekly_date_range
from graph_building.utilities.feature_utils import get_target_sunday, get_historical_dates, get_future_dates
from graph_building.utilities.phase_utils import load_phases, get_phase_for_date


# Columns that should use logit default value instead of zero
LOGIT_COLUMNS = {
    'proportion_logit'
}


class GraphBuilder:
    """
    Builder class for creating heterogeneous graphs from COVID-19 data.
    
    Uses PyTorch Geometric's HeteroData to create graphs with:
    - Node types: region, variant
    - Edge types: mobility, distance, neighbourhood (region-region),
                  has (region-variant), in (variant-region)
    """
    
    def __init__(
        self,
        region_selector: RegionSelector,
        variant_edge_thresholds: Optional[Dict] = None,
        weekly_dir: Optional[Path] = None,
        daily_dir: Optional[Path] = None,
    ):
        """
        Initialize the GraphBuilder.
        
        Args:
            region_selector: A configured RegionSelector instance with the desired
                           region selection. Must be complete (all counties covered).
        
        Raises:
            ValueError: If region_selector is not complete.
        """
        self._validate_graph_dates()

        self.region_selector = region_selector
        self.region_selector.is_complete()  # Raises ValueError if incomplete
        
        # Output directories. Override to write a dataset (e.g. an alternate
        # edge-filter ruleset) into its own subfolder without touching the others.
        self.weekly_dir = Path(weekly_dir) if weekly_dir else WEEKLY_GRAPHS_PATH
        self.daily_dir = Path(daily_dir) if daily_dir else DAILY_GRAPHS_PATH

        # Initialize all builders. The variant edge builder's thresholds are the
        # dataset's edge-filter ruleset (defaults to the production filter in config).
        self.county_edge_builder = CountyEdgeBuilder()
        self.variant_edge_builder = VariantEdgeBuilder(**(variant_edge_thresholds or {}))
        self.region_feature_builder = RegionFeatureBuilder()
        self.variant_feature_builder = VariantFeatureBuilder()
        
        # Load COVID-19 phases for phase/subphase attribution
        self.phases_df = load_phases(PHASES_CSV_PATH)
        
        # Pre-compute static edges (neighbourhood and distance don't change by date)
        self._static_edges = self.county_edge_builder.generate_static_edges(self.region_selector)
    
    def _get_default_value(self, column: str) -> float:
        """Get the default value for a column when data is missing."""
        if column in LOGIT_COLUMNS or 'logit' in column.lower():
            return DEFAULT_VARIANT_LOGIT_VALUE
        return DEFAULT_VARIANT_NUMERIC_VALUE
    
    def _validate_graph_dates(self):
        """Assert that graph dates are within variant data date range."""
        def parse_year_week(date_str: str) -> tuple:
            """Parse YYYY-WW format to (year, week) tuple."""
            parts = date_str.split("-")
            if len(parts) != 2:
                raise ValueError(f"Invalid date format: {date_str}. Expected YYYY-WW")
            return (int(parts[0]), int(parts[1]))
        
        def compare_dates(date1: str, date2: str) -> int:
            """Compare two dates in YYYY-WW format."""
            y1, w1 = parse_year_week(date1)
            y2, w2 = parse_year_week(date2)
            if y1 < y2:
                return -1
            elif y1 > y2:
                return 1
            else:
                if w1 < w2:
                    return -1
                elif w1 > w2:
                    return 1
                else:
                    return 0
        
        # Check that graph start date >= variant data start date
        if compare_dates(GRAPH_START_DATE, VARIANT_DATA_START_DATE) < 0:
            raise ValueError(
                f"GRAPH_START_DATE ({GRAPH_START_DATE}) must be >= VARIANT_DATA_START_DATE ({VARIANT_DATA_START_DATE})"
            )
        
        # Check that graph end date <= variant data end date
        if compare_dates(GRAPH_END_DATE, VARIANT_DATA_END_DATE) > 0:
            raise ValueError(
                f"GRAPH_END_DATE ({GRAPH_END_DATE}) must be <= VARIANT_DATA_END_DATE ({VARIANT_DATA_END_DATE})"
            )
    
    def _build_region_node_index(
        self, 
        region_codes_df: pd.DataFrame
    ) -> Dict[Tuple[int, str], int]:
        """
        Build a mapping from (region_code, region_type) to integer node index.
        
        Args:
            region_codes_df: DataFrame with 'region_code' and 'region_type' columns.
        
        Returns:
            Dictionary mapping (region_code, region_type) -> node index.
        """
        node_index = {}
        for idx, row in region_codes_df.iterrows():
            key = (int(row['region_code']), row['region_type'])
            if key not in node_index:
                node_index[key] = len(node_index)
        return node_index
    
    def _build_variant_node_index(
        self, 
        variant_ids_df: pd.DataFrame
    ) -> Dict[str, int]:
        """
        Build a mapping from variant name to integer node index.
        
        Args:
            variant_ids_df: DataFrame with 'variant' column.
        
        Returns:
            Dictionary mapping variant_name -> node index.
        """
        node_index = {}
        for idx, row in variant_ids_df.iterrows():
            variant = row['variant']
            if variant not in node_index:
                node_index[variant] = len(node_index)
        return node_index
    
    def _convert_region_edges_to_indices(
        self,
        edges_df: pd.DataFrame,
        region_node_index: Dict[Tuple[int, str], int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert region edge DataFrame to edge index tensors.
        
        Args:
            edges_df: DataFrame with start_region_code, start_region_type,
                     end_region_code, end_region_type columns.
            region_node_index: Mapping from (region_code, region_type) to index.
        
        Returns:
            Tuple of (edge_index tensor [2, num_edges], valid_mask for feature filtering).
        """
        src_indices = []
        dst_indices = []
        valid_rows = []
        
        for idx, row in edges_df.iterrows():
            src_key = (int(row['start_region_code']), row['start_region_type'])
            dst_key = (int(row['end_region_code']), row['end_region_type'])
            
            if src_key in region_node_index and dst_key in region_node_index:
                src_indices.append(region_node_index[src_key])
                dst_indices.append(region_node_index[dst_key])
                valid_rows.append(idx)
        
        assert len(src_indices) > 0, "No valid region edges found"
        
        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        return edge_index, valid_rows
    
    def _convert_variant_edges_to_indices(
        self,
        edges_df: pd.DataFrame,
        region_node_index: Dict[Tuple[int, str], int],
        variant_node_index: Dict[str, int]
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """
        Convert variant edge DataFrame to edge index tensors for both directions.
        
        Args:
            edges_df: DataFrame with region_code, region_type, variant columns.
            region_node_index: Mapping from (region_code, region_type) to index.
            variant_node_index: Mapping from variant name to index.
        
        Returns:
            Tuple of (region_to_variant edge_index, variant_to_region edge_index, valid_rows).
        """
        region_indices = []
        variant_indices = []
        valid_rows = []
        
        for idx, row in edges_df.iterrows():
            region_key = (int(row['region_code']), row['region_type'])
            variant = row['variant']
            
            if region_key in region_node_index and variant in variant_node_index:
                region_indices.append(region_node_index[region_key])
                variant_indices.append(variant_node_index[variant])
                valid_rows.append(idx)
        
        if not region_indices:
            empty = torch.empty((2, 0), dtype=torch.long)
            return empty, empty, []
        
        # region -> variant edges
        region_to_variant = torch.tensor(
            [region_indices, variant_indices], dtype=torch.long
        )
        
        # variant -> region edges (reverse direction, same features)
        variant_to_region = torch.tensor(
            [variant_indices, region_indices], dtype=torch.long
        )
        
        return region_to_variant, variant_to_region, valid_rows
    
    def _build_graph_core(
        self,
        date: str,
        region_node_index: Optional[Dict[Tuple[int, str], int]] = None,
        variant_node_index: Optional[Dict[str, int]] = None,
    ) -> Tuple[HeteroData, Dict[Tuple[int, str], int], Dict[str, int]]:
        """
        Build a complete HeteroData graph for a specific date.
        
        This is the core graph building method. If node indices are provided,
        it uses those fixed indices and fills missing data with defaults.
        If indices are None, it determines the node set from the current data.
        
        Args:
            date: Date string in YYYY-MM-DD format.
            region_node_index: Optional fixed mapping from (region_code, region_type) to index.
                              If None, determined from current region selection.
            variant_node_index: Optional fixed mapping from variant name to index.
                               If None, determined from connected variants at this date.
        
        Returns:
            Tuple of (HeteroData, region_node_index, variant_node_index).
            The returned node indices can be used to build other graphs with the same node set.
        """
        data = HeteroData()
        
        use_fixed_regions = region_node_index is not None
        use_fixed_variants = variant_node_index is not None

        # 1. Get region node features
        region_features = self.region_feature_builder.generate_region_features(
            self.region_selector, date
        )

        if not use_fixed_regions:
            region_node_index = self._build_region_node_index(region_features.region_codes)
        
        # Get unique region rows (first occurrence of each unique region)
        region_codes_with_data = region_features.region_codes.copy()
        region_codes_with_data['_node_key'] = list(zip(
            region_codes_with_data['region_code'].astype(int),
            region_codes_with_data['region_type']
        ))
        unique_region_mask = ~region_codes_with_data['_node_key'].duplicated(keep='first')
        unique_region_indices = region_codes_with_data[unique_region_mask].index
        
        unique_region_data = region_features.data.loc[unique_region_indices]
        unique_region_codes = region_features.region_codes.loc[unique_region_indices]

        if region_features.feature_columns:
            region_x = torch.tensor(
                unique_region_data[region_features.feature_columns].values,
                dtype=torch.float32
            )
            data[NODE_TYPE_REGION].x = region_x

        if region_features.target_columns:
            region_y = torch.tensor(
                unique_region_data[region_features.target_columns].values,
                dtype=torch.float32
            )
            data[NODE_TYPE_REGION].y = region_y

        data[NODE_TYPE_REGION].region_codes = unique_region_codes['region_code'].tolist()
        data[NODE_TYPE_REGION].region_types = unique_region_codes['region_type'].tolist()
        
        for col in region_features.metadata_columns:
            if col in unique_region_data.columns:
                values = unique_region_data[col].tolist()
                setattr(data[NODE_TYPE_REGION], f"metadata_{col}", values)

        data.region_feature_columns = region_features.feature_columns
        data.region_target_columns = region_features.target_columns
        data.region_metadata_columns = region_features.metadata_columns

        # 2. Get variant edges and features
        variant_edges = self.variant_edge_builder.generate_variant_edges(
            self.region_selector, date
        )
        variant_edges_df = variant_edges.variant_edges
        variant_features = self.variant_feature_builder.generate_variant_features(date)

        if len(variant_edges_df) > 0:
            connected_variants = set(variant_edges_df['variant'].unique())
        else:
            connected_variants = set()

        if not use_fixed_variants:
            if len(variant_features.variant_ids) > 0:
                connected_mask = variant_features.variant_ids['variant'].isin(connected_variants)
                connected_variant_ids = variant_features.variant_ids[connected_mask].copy()
                unique_variant_mask = ~connected_variant_ids['variant'].duplicated(keep='first')
                unique_variant_ids_df = connected_variant_ids[unique_variant_mask]
            else:
                unique_variant_ids_df = variant_features.variant_ids
            
            variant_node_index = self._build_variant_node_index(unique_variant_ids_df)

        # 3. Set variant node data (with existence tracking for fixed node set)
        num_variants = len(variant_node_index)

        if num_variants > 0:
            available_variants = set(variant_features.variant_ids['variant'].unique()) if len(variant_features.variant_ids) > 0 else set()

            variant_exists = torch.zeros(num_variants, dtype=torch.bool)

            num_variant_features = len(variant_features.feature_columns) if variant_features.feature_columns else 0
            num_variant_targets = len(variant_features.target_columns) if variant_features.target_columns else 0
            
            if num_variant_features > 0:
                variant_x = torch.full((num_variants, num_variant_features), DEFAULT_VARIANT_NUMERIC_VALUE)
                # Logit columns use the logit default instead of zero
                for f_idx, col in enumerate(variant_features.feature_columns):
                    if col in LOGIT_COLUMNS or 'logit' in col.lower():
                        variant_x[:, f_idx] = DEFAULT_VARIANT_LOGIT_VALUE
            
            if num_variant_targets > 0:
                variant_y = torch.full((num_variants, num_variant_targets), DEFAULT_VARIANT_NUMERIC_VALUE)
                for t_idx, col in enumerate(variant_features.target_columns):
                    if col in LOGIT_COLUMNS or 'logit' in col.lower():
                        variant_y[:, t_idx] = DEFAULT_VARIANT_LOGIT_VALUE
            
            index_to_variant = {idx: var for var, idx in variant_node_index.items()}
            variant_ids_list = [index_to_variant[i] for i in range(num_variants)]

            if len(variant_features.variant_ids) > 0:
                for _, row in variant_features.variant_ids.iterrows():
                    variant = row['variant']
                    if variant in variant_node_index:
                        node_idx = variant_node_index[variant]
                        variant_exists[node_idx] = True

                        orig_idx = row.name
                        
                        assert num_variant_features > 0, "No variant features found"
                        for f_idx, col in enumerate(variant_features.feature_columns):
                            if col in variant_features.data.columns:
                                variant_x[node_idx, f_idx] = float(variant_features.data.loc[orig_idx, col])
                        
                        for t_idx, col in enumerate(variant_features.target_columns):
                            if col in variant_features.data.columns:
                                variant_y[node_idx, t_idx] = float(variant_features.data.loc[orig_idx, col])

            data[NODE_TYPE_VARIANT].x = variant_x
            data[NODE_TYPE_VARIANT].y = variant_y
            
            data[NODE_TYPE_VARIANT].variant_ids = variant_ids_list
            data[NODE_TYPE_VARIANT].variant_exists = variant_exists

        data.variant_feature_columns = variant_features.feature_columns
        data.variant_target_columns = variant_features.target_columns
        data.variant_metadata_columns = variant_features.metadata_columns

        # 4. Set static edges (neighbourhood, distance)
        # Neighbourhood edges
        neighbourhood_df = self._static_edges.neighbourhood_edges
        neighbourhood_edge_index, neighbourhood_valid_rows = self._convert_region_edges_to_indices(
            neighbourhood_df, region_node_index
        )
        data[EDGE_TYPE_NEIGHBOURHOOD].edge_index = neighbourhood_edge_index
        
        if len(neighbourhood_valid_rows) > 0:
            neighbourhood_features = torch.tensor(
                neighbourhood_df.loc[neighbourhood_valid_rows, 
                                    self._static_edges.feature_columns].values,
                dtype=torch.float32
            )
            data[EDGE_TYPE_NEIGHBOURHOOD].edge_attr = neighbourhood_features
        
        data.neighbourhood_feature_columns = self._static_edges.feature_columns
        data.neighbourhood_metadata_columns = self._static_edges.metadata_columns
        data.neighbourhood_target_columns = []
        
        # Distance edges
        distance_df = self._static_edges.distance_edges
        distance_edge_index, distance_valid_rows = self._convert_region_edges_to_indices(
            distance_df, region_node_index
        )
        data[EDGE_TYPE_DISTANCE].edge_index = distance_edge_index
        
        if len(distance_valid_rows) > 0:
            distance_features = torch.tensor(
                distance_df.loc[distance_valid_rows, 
                               self._static_edges.feature_columns].values,
                dtype=torch.float32
            )
            data[EDGE_TYPE_DISTANCE].edge_attr = distance_features
        
        data.distance_feature_columns = self._static_edges.feature_columns
        data.distance_metadata_columns = self._static_edges.metadata_columns
        data.distance_target_columns = []  # Static edges have no targets
        
        # 5. Set mobility edges
        mobility_edges = self.county_edge_builder.generate_mobility_edges(
            self.region_selector, date
        )
        mobility_df = mobility_edges.mobility_edges
        
        mobility_edge_index, mobility_valid_rows = self._convert_region_edges_to_indices(
            mobility_df, region_node_index
        )
        data[EDGE_TYPE_MOBILITY].edge_index = mobility_edge_index
        
        if len(mobility_valid_rows) > 0:
            mobility_features = torch.tensor(
                mobility_df.loc[mobility_valid_rows, 
                               mobility_edges.feature_columns].values,
                dtype=torch.float32
            )
            data[EDGE_TYPE_MOBILITY].edge_attr = mobility_features
        
        data.mobility_feature_columns = mobility_edges.feature_columns
        data.mobility_metadata_columns = mobility_edges.metadata_columns
        data.mobility_target_columns = mobility_edges.target_columns
        
        # 6. Set variant edges (region-has-variant and variant-in-region)
        assert num_variants > 0, "No variants found"
        assert len(variant_edges_df) > 0, "No variant edges found"
        region_to_variant, variant_to_region, variant_valid_rows = \
            self._convert_variant_edges_to_indices(
                variant_edges_df, region_node_index, variant_node_index
            )
        
        data[EDGE_TYPE_REGION_HAS_VARIANT].edge_index = region_to_variant
        data[EDGE_TYPE_VARIANT_IN_REGION].edge_index = variant_to_region
        
        if len(variant_valid_rows) > 0 and variant_edges.feature_columns:
            variant_edge_features = torch.tensor(
                variant_edges_df.loc[variant_valid_rows, 
                                    variant_edges.feature_columns].values,
                dtype=torch.float32
            )
            data[EDGE_TYPE_REGION_HAS_VARIANT].edge_attr = variant_edge_features
            data[EDGE_TYPE_VARIANT_IN_REGION].edge_attr = variant_edge_features.clone()
        
        if len(variant_valid_rows) > 0 and variant_edges.target_columns:
            variant_edge_targets = torch.tensor(
                variant_edges_df.loc[variant_valid_rows, 
                                    variant_edges.target_columns].values,
                dtype=torch.float32
            )
            data[EDGE_TYPE_REGION_HAS_VARIANT].edge_y = variant_edge_targets
            data[EDGE_TYPE_VARIANT_IN_REGION].edge_y = variant_edge_targets.clone()

        
        data.variant_edge_feature_columns = variant_edges.feature_columns
        data.variant_edge_metadata_columns = variant_edges.metadata_columns
        data.variant_edge_target_columns = variant_edges.target_columns
        
        # 7. Add graph-level attributes
        data.date = date

        phase, subphase = get_phase_for_date(date, self.phases_df)
        data.phase = phase
        data.subphase = subphase
        data.is_holdout = (phase == HOLDOUT_PHASE)
        
        return data, region_node_index, variant_node_index
    
    def build_graph(self, date: str, is_weekly: bool = True) -> HeteroData:
        """
        Build a heterogeneous graph for a specific date with temporal data.
        
        This method:
        1. Builds the current graph using _build_graph_core()
        2. Builds historical graphs with the same fixed node set
        3. Builds future graphs with the same fixed node set  
        4. Attaches history/future as lists of HeteroData objects
        5. Extracts tensor shortcuts for quick feature access
        
        Args:
            date: Date string in YYYY-MM-DD format.
            is_weekly: If True, use weekly temporal configuration (8 weeks history,
                      week-based prediction horizons). If False, use daily configuration
                      (7 days history, day-based prediction horizons).
        
        Returns:
            HeteroData object containing:
            - Node features, targets, and metadata for region and variant nodes
            - Edge indices and features for all edge types
            - history_graphs: List[HeteroData] for historical snapshots
            - future_graphs: List[HeteroData] for future snapshots  
            - Tensor shortcuts (x_history, y_future, etc.)
            - Column mappings as graph-level attributes
            - Graph-level attributes (date, is_holdout, is_weekly)
        
        Raises:
            AssertionError: If any region or variant node has no edges in current graph.
        """
        if is_weekly:
            history_steps = WEEKLY_HISTORY_WEEKS
            prediction_horizons = WEEKLY_PREDICTION_HORIZONS
            step_days = 7
        else:
            history_steps = DAILY_HISTORY_DAYS
            prediction_horizons = DAILY_PREDICTION_HORIZONS
            step_days = 1

        # 1. Build current graph (determines node set)
        data, region_node_index, variant_node_index = self._build_graph_core(date)

        self._validate_region_nodes_connected(data, region_node_index)

        data.is_weekly = is_weekly

        # 2. Build historical graphs (with fixed node set)
        history_dates = get_historical_dates(date, history_steps, step_days)
        history_graphs = []
        
        for hist_date in history_dates:
            try:
                hist_graph, _, _ = self._build_graph_core(
                    hist_date,
                    region_node_index=region_node_index,
                    variant_node_index=variant_node_index,
                )
                history_graphs.append(hist_graph)
            except Exception as e:
                # If we can't build a historical graph, create empty placeholder
                print(f"Warning: Could not build historical graph for {hist_date}: {e}")
                history_graphs.append(None)
        
        data.history_graphs = history_graphs
        data.history_dates = history_dates

        # 3. Build future graphs (with fixed node set)
        future_dates = get_future_dates(date, prediction_horizons, step_days)
        future_graphs = []
        
        for future_date in future_dates:
            try:
                future_graph, _, _ = self._build_graph_core(
                    future_date,
                    region_node_index=region_node_index,
                    variant_node_index=variant_node_index,
                )
                future_graphs.append(future_graph)
            except Exception as e:
                # If we can't build a future graph, create empty placeholder
                print(f"Warning: Could not build future graph for {future_date}: {e}")
                future_graphs.append(None)
        
        data.future_graphs = future_graphs
        data.future_dates = future_dates
        data.prediction_horizons = prediction_horizons

        # 3.5. Store phase and holdout by horizon
        # Horizon 0 = current graph, horizons 1+ = future graphs
        data.phase_by_horizon = {}
        data.holdout_by_horizon = {}

        for i, hist_graph in enumerate(history_graphs):
            if hist_graph is not None:
                # History index: -history_steps, ..., -2, -1
                hist_idx = -(len(history_graphs) - i)
                data.phase_by_horizon[hist_idx] = hist_graph.phase
                data.holdout_by_horizon[hist_idx] = hist_graph.is_holdout

        data.phase_by_horizon[0] = data.phase
        data.holdout_by_horizon[0] = data.is_holdout

        for i, future_graph in enumerate(future_graphs):
            if future_graph is not None:
                # Future graphs are offset by 1: horizon 1 = first future, horizon 2 = second future, etc.
                horizon_idx = i + 1
                data.phase_by_horizon[horizon_idx] = future_graph.phase
                data.holdout_by_horizon[horizon_idx] = future_graph.is_holdout

        # 4. Extract tensor shortcuts
        self._extract_tensor_shortcuts(
            data, 
            history_graphs, 
            future_graphs,
            region_node_index,
            variant_node_index,
        )
        
        return data
    
    def _extract_tensor_shortcuts(
        self,
        data: HeteroData,
        history_graphs: List[Optional[HeteroData]],
        future_graphs: List[Optional[HeteroData]],
        region_node_index: Dict[Tuple[int, str], int],
        variant_node_index: Dict[str, int],
    ):
        """
        Extract tensor shortcuts from history/future graphs for quick access.
        
        Populates:
        - data["region"].x_history, data["region"].y_future
        - data["variant"].x_history, data["variant"].y_future  
        - data.region_variant_edge_features_history/future
        - data.region_variant_edge_exists_history/future
        """
        num_regions = len(region_node_index)
        num_variants = len(variant_node_index)
        num_history = len(history_graphs)
        num_future = len(future_graphs)

        num_region_features = data[NODE_TYPE_REGION].x.shape[1] if hasattr(data[NODE_TYPE_REGION], 'x') else 0
        num_variant_features = data[NODE_TYPE_VARIANT].x.shape[1] if hasattr(data[NODE_TYPE_VARIANT], 'x') and num_variants > 0 else 0
        num_edge_features = len(data.variant_edge_feature_columns) if hasattr(data, 'variant_edge_feature_columns') else 0

        # Region tensor shortcuts
        if num_region_features > 0:
            # x_history: [N_region, T_hist, F]
            x_history = torch.zeros(num_regions, num_history, num_region_features)
            for t, graph in enumerate(history_graphs):
                if graph is not None and hasattr(graph[NODE_TYPE_REGION], 'x'):
                    x_history[:, t, :] = graph[NODE_TYPE_REGION].x
            data[NODE_TYPE_REGION].x_history = x_history
            
            # y_future: [N_region, T_future, F]
            y_future = torch.zeros(num_regions, num_future, num_region_features)
            for t, graph in enumerate(future_graphs):
                if graph is not None and hasattr(graph[NODE_TYPE_REGION], 'x'):
                    y_future[:, t, :] = graph[NODE_TYPE_REGION].x
            data[NODE_TYPE_REGION].y_future = y_future

        # Variant tensor shortcuts
        if num_variants > 0 and num_variant_features > 0:
            # x_history: [N_variant, T_hist, F]
            x_history = torch.full((num_variants, num_history, num_variant_features), 
                                   DEFAULT_VARIANT_NUMERIC_VALUE)
            for t, graph in enumerate(history_graphs):
                if graph is not None and hasattr(graph[NODE_TYPE_VARIANT], 'x'):
                    x_history[:, t, :] = graph[NODE_TYPE_VARIANT].x
            data[NODE_TYPE_VARIANT].x_history = x_history
            
            # y_future: [N_variant, T_future, F]
            y_future = torch.full((num_variants, num_future, num_variant_features),
                                  DEFAULT_VARIANT_NUMERIC_VALUE)
            for t, graph in enumerate(future_graphs):
                if graph is not None and hasattr(graph[NODE_TYPE_VARIANT], 'x'):
                    y_future[:, t, :] = graph[NODE_TYPE_VARIANT].x
            data[NODE_TYPE_VARIANT].y_future = y_future

        # Edge tensor shortcuts (dense format)
        if num_variants > 0 and num_edge_features > 0:
            features_history = torch.full(
                (num_regions, num_variants, num_history, num_edge_features),
                DEFAULT_VARIANT_NUMERIC_VALUE
            )
            features_future = torch.full(
                (num_regions, num_variants, num_future, num_edge_features),
                DEFAULT_VARIANT_NUMERIC_VALUE
            )
            exists_history = torch.zeros(num_regions, num_variants, num_history, dtype=torch.bool)
            exists_future = torch.zeros(num_regions, num_variants, num_future, dtype=torch.bool)

            # Logit columns use the logit default instead of zero
            for f_idx, col in enumerate(data.variant_edge_feature_columns):
                if col in LOGIT_COLUMNS or 'logit' in col.lower():
                    features_history[:, :, :, f_idx] = DEFAULT_VARIANT_LOGIT_VALUE
                    features_future[:, :, :, f_idx] = DEFAULT_VARIANT_LOGIT_VALUE

            for t, graph in enumerate(history_graphs):
                if graph is not None:
                    self._fill_dense_edge_tensor(
                        graph, features_history[:, :, t, :], exists_history[:, :, t],
                        region_node_index, variant_node_index
                    )

            for t, graph in enumerate(future_graphs):
                if graph is not None:
                    self._fill_dense_edge_tensor(
                        graph, features_future[:, :, t, :], exists_future[:, :, t],
                        region_node_index, variant_node_index
                    )
            
            data.region_variant_edge_features_history = features_history
            data.region_variant_edge_features_future = features_future
            data.region_variant_edge_exists_history = exists_history
            data.region_variant_edge_exists_future = exists_future
            data.region_variant_edge_feature_columns = data.variant_edge_feature_columns
    
    def _fill_dense_edge_tensor(
        self,
        graph: HeteroData,
        features: torch.Tensor,  # [N_region, N_variant, F]
        exists: torch.Tensor,     # [N_region, N_variant]
        region_node_index: Dict[Tuple[int, str], int],
        variant_node_index: Dict[str, int],
    ):
        """Fill dense edge tensor from a graph's sparse edge representation."""
        if EDGE_TYPE_REGION_HAS_VARIANT not in graph.edge_types:
            return
        
        edge_index = graph[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
        if edge_index.numel() == 0:
            return
        
        edge_attr = graph[EDGE_TYPE_REGION_HAS_VARIANT].edge_attr if hasattr(
            graph[EDGE_TYPE_REGION_HAS_VARIANT], 'edge_attr'
        ) else None
        
        num_edges = edge_index.shape[1]
        for e in range(num_edges):
            r_idx = edge_index[0, e].item()
            v_idx = edge_index[1, e].item()
            exists[r_idx, v_idx] = True
            if edge_attr is not None:
                features[r_idx, v_idx, :] = edge_attr[e]
    
    def _validate_region_nodes_connected(
        self,
        data: HeteroData,
        region_node_index: Dict[Tuple[int, str], int]
    ):
        """
        Assert that no region nodes are disconnected.
        
        Raises:
            AssertionError: If any region node has no edges.
        """
        num_region_nodes = len(region_node_index)
        region_has_edges = set()
        
        # Check region-region edges
        for edge_type in [EDGE_TYPE_MOBILITY, EDGE_TYPE_DISTANCE, EDGE_TYPE_NEIGHBOURHOOD]:
            if edge_type in data.edge_types:
                edge_index = data[edge_type].edge_index
                if edge_index.numel() > 0:
                    region_has_edges.update(edge_index[0].tolist())
                    region_has_edges.update(edge_index[1].tolist())
        
        # Check region-variant edges
        if EDGE_TYPE_REGION_HAS_VARIANT in data.edge_types:
            edge_index = data[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
            if edge_index.numel() > 0:
                region_has_edges.update(edge_index[0].tolist())
        
        # Check variant-region edges
        if EDGE_TYPE_VARIANT_IN_REGION in data.edge_types:
            edge_index = data[EDGE_TYPE_VARIANT_IN_REGION].edge_index
            if edge_index.numel() > 0:
                region_has_edges.update(edge_index[1].tolist())
        
        # Validate all region nodes have edges
        disconnected_regions = set(range(num_region_nodes)) - region_has_edges
        if disconnected_regions:
            index_to_region = {v: k for k, v in region_node_index.items()}
            disconnected_region_codes = [index_to_region[idx] for idx in disconnected_regions]
            raise AssertionError(
                f"Found {len(disconnected_regions)} disconnected region nodes: "
                f"{disconnected_region_codes[:5]}{'...' if len(disconnected_region_codes) > 5 else ''}"
            )
    
    
    def build_all_graphs(
        self, 
        output_daily: bool = True, 
        output_weekly: bool = True,
        verbose: bool = True
    ) -> Dict[str, List[str]]:
        """
        Build and save graphs for the entire date range defined in config.
        
        Daily graphs: All days from start to end date (inclusive)
        Weekly graphs: Only Sundays in the date range
        
        Args:
            output_daily: If True, save daily graphs to daily/ subdirectory.
            output_weekly: If True, save weekly graphs to weekly/ subdirectory.
            verbose: If True, print progress information.
        
        Returns:
            Dictionary with 'daily' and 'weekly' keys containing lists of
            saved file paths.
        """
        from datetime import timedelta
        
        # Generate weekly dates (Sundays only)
        weekly_dates = generate_weekly_date_range(GRAPH_START_DATE, GRAPH_END_DATE)
        
        # Generate daily dates (all days from first Sunday to last Sunday)
        if weekly_dates:
            start_date = pd.to_datetime(weekly_dates[0])
            end_date = pd.to_datetime(weekly_dates[-1])
            daily_dates = []
            current_date = start_date
            while current_date <= end_date:
                daily_dates.append(current_date.strftime("%Y-%m-%d"))
                current_date += timedelta(days=1)
        else:
            daily_dates = []
        
        # Create output directories
        if output_daily:
            self.daily_dir.mkdir(parents=True, exist_ok=True)
        if output_weekly:
            self.weekly_dir.mkdir(parents=True, exist_ok=True)
        
        saved_files = {'daily': [], 'weekly': []}
        
        # Build daily graphs
        if output_daily:
            if verbose:
                print(f"\nBuilding {len(daily_dates)} daily graphs...")
            for i, date in enumerate(daily_dates):
                if verbose and (i + 1) % 10 == 0 or i == 0 or i == len(daily_dates) - 1:
                    phase, _ = get_phase_for_date(date, self.phases_df)
                    holdout_str = " [HOLDOUT]" if phase == HOLDOUT_PHASE else ""
                    print(f"  Daily graph {i+1}/{len(daily_dates)}: {date}{holdout_str}")
                
                try:
                    graph = self.build_graph(date, is_weekly=False)
                    daily_path = self.daily_dir / f"graph_{date}.pt"
                    torch.save(graph, daily_path)
                    saved_files['daily'].append(str(daily_path))
                except Exception as e:
                    print(f"Error building daily graph for {date}: {e}")
                    raise
        
        # Build weekly graphs (Sundays only)
        if output_weekly:
            if verbose:
                print(f"\nBuilding {len(weekly_dates)} weekly graphs (Sundays only)...")
            for i, date in enumerate(weekly_dates):
                if verbose:
                    phase, _ = get_phase_for_date(date, self.phases_df)
                    holdout_str = " [HOLDOUT]" if phase == HOLDOUT_PHASE else ""
                    print(f"  Weekly graph {i+1}/{len(weekly_dates)}: {date}{holdout_str}")
                
                try:
                    graph = self.build_graph(date, is_weekly=True)
                    weekly_path = self.weekly_dir / f"graph_{date}.pt"
                    torch.save(graph, weekly_path)
                    saved_files['weekly'].append(str(weekly_path))
                except Exception as e:
                    print(f"Error building weekly graph for {date}: {e}")
                    raise
        
        if verbose:
            print(f"\nCompleted building graphs.")
            if output_daily:
                print(f"  Daily graphs: {len(saved_files['daily'])} files")
                print(f"    Directory: {self.daily_dir}")
            if output_weekly:
                print(f"  Weekly graphs: {len(saved_files['weekly'])} files")
                print(f"    Directory: {self.weekly_dir}")
            
            # Count holdout vs training for weekly graphs
            if output_weekly:
                holdout_count = sum(1 for d in weekly_dates if get_phase_for_date(d, self.phases_df)[0] == HOLDOUT_PHASE)
                train_count = len(weekly_dates) - holdout_count
                print(f"  Weekly - Training: {train_count}, Holdout: {holdout_count}")
            
            # Count holdout vs training for daily graphs
            if output_daily:
                holdout_count = sum(1 for d in daily_dates if get_phase_for_date(d, self.phases_df)[0] == HOLDOUT_PHASE)
                train_count = len(daily_dates) - holdout_count
                print(f"  Daily - Training: {train_count}, Holdout: {holdout_count}")
        
        return saved_files


if __name__ == "__main__":
    """
    Example script demonstrating graph building:
    - Create a region selection with mixed granularity
    - Build a single graph for a specific date
    - Show graph structure
    """
    print("Creating region selector...")
    selector = RegionSelector()
    
    # Add RORs for some states
    selector.add_subregions("state", 8, "ror")  # Baden-Württemberg
    selector.add_subregions("state", 9, "ror")  # Bavaria
    
    # Fill remaining states at state level
    selector.fill("state")
    
    print(f"Region selection: {selector}")
    
    # Create graph builder
    print("\nInitializing graph builder...")
    builder = GraphBuilder(region_selector=selector)
    
    # Build a single graph
    test_date = "2022-01-16"  # A Sunday
    print(f"\nBuilding graph for {test_date}...")
    graph = builder.build_graph(test_date, is_weekly=True)
    
    # Print graph information
    print("GRAPH SUMMARY")
    print(f"Date: {graph.date}")
    print(f"Is Holdout: {graph.is_holdout}")
    print(f"\nNode Types: {graph.node_types}")
    print(f"Edge Types: {graph.edge_types}")
    
    for node_type in graph.node_types:
        print(f"\n{node_type.upper()} Nodes:")
        print(f"  Count: {graph[node_type].num_nodes}")
        if hasattr(graph[node_type], 'x'):
            print(f"  Features shape: {graph[node_type].x.shape}")
        if hasattr(graph[node_type], 'y'):
            print(f"  Targets shape: {graph[node_type].y.shape}")
    
    for edge_type in graph.edge_types:
        print(f"\n{edge_type} Edges:")
        print(f"  Count: {graph[edge_type].num_edges}")
        if hasattr(graph[edge_type], 'edge_attr'):
            print(f"  Features shape: {graph[edge_type].edge_attr.shape}")
        if hasattr(graph[edge_type], 'edge_y'):
            print(f"  Targets shape: {graph[edge_type].edge_y.shape}")
    
    print("COLUMN MAPPINGS")
    print(f"Region feature columns: {graph.region_feature_columns[:5]}...")
    print(f"Region target columns: {graph.region_target_columns[:5]}...")
    print(f"Variant feature columns: {graph.variant_feature_columns[:5]}...")
    print(f"Variant edge feature columns: {graph.variant_edge_feature_columns[:5]}...")
    
    print("TEMPORAL DATA")
    print(f"Is Weekly: {graph.is_weekly}")
    print(f"Prediction Horizons: {graph.prediction_horizons}")
    print(f"History Dates: {graph.history_dates[:3]}... ({len(graph.history_dates)} total)")
    print(f"Future Dates: {graph.future_dates[:3]}... ({len(graph.future_dates)} total)")
    
    # Show history/future graphs (full HeteroData objects)
    print(f"\nHistory Graphs: {len(graph.history_graphs)} HeteroData objects")
    print(f"Future Graphs: {len(graph.future_graphs)} HeteroData objects")
    
    # Show a sample history graph
    if graph.history_graphs and graph.history_graphs[0] is not None:
        hist_sample = graph.history_graphs[0]
        print(f"\nSample history graph (t=-{len(graph.history_graphs)}):")
        print(f"  Date: {hist_sample.date}")
        print(f"  Region nodes: {hist_sample[NODE_TYPE_REGION].num_nodes}")
        print(f"  Variant nodes: {hist_sample[NODE_TYPE_VARIANT].num_nodes}")
        if hasattr(hist_sample[NODE_TYPE_VARIANT], 'variant_exists'):
            exists_count = hist_sample[NODE_TYPE_VARIANT].variant_exists.sum().item()
            print(f"  Variants with data: {exists_count}/{len(hist_sample[NODE_TYPE_VARIANT].variant_exists)}")
    
    # Show variant_exists on current graph
    if hasattr(graph[NODE_TYPE_VARIANT], 'variant_exists'):
        exists_count = graph[NODE_TYPE_VARIANT].variant_exists.sum().item()
        print(f"\nCurrent graph variant_exists: {exists_count}/{len(graph[NODE_TYPE_VARIANT].variant_exists)} variants have data")
    
    # Tensor shortcuts
    print("TENSOR SHORTCUTS")

    if hasattr(graph[NODE_TYPE_REGION], 'x_history'):
        print(f"Region x_history shape: {graph[NODE_TYPE_REGION].x_history.shape}")
        print(f"Region y_future shape: {graph[NODE_TYPE_REGION].y_future.shape}")
    
    if hasattr(graph[NODE_TYPE_VARIANT], 'x_history'):
        print(f"Variant x_history shape: {graph[NODE_TYPE_VARIANT].x_history.shape}")
        print(f"Variant y_future shape: {graph[NODE_TYPE_VARIANT].y_future.shape}")
    
    if hasattr(graph, 'region_variant_edge_features_history'):
        print(f"\nRegion-Variant edge features_history shape: {graph.region_variant_edge_features_history.shape}")
        print(f"Region-Variant edge features_future shape: {graph.region_variant_edge_features_future.shape}")
        print(f"Region-Variant edge exists_history shape: {graph.region_variant_edge_exists_history.shape}")
        print(f"Region-Variant edge exists_future shape: {graph.region_variant_edge_exists_future.shape}")
