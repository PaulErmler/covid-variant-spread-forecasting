"""
RegionFeatureBuilder class for generating node features for regions.

The RegionFeatureBuilder loads region feature data from CSV files and generates
node features for regions based on a given date and region selection.
"""

import pandas as pd
from dataclasses import dataclass
from typing import Optional, List
from pathlib import Path
import sys

# Add parent directory to path to import config
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from config import (
    REGION_FEATURES_OUTPUT_PATH,
    COUNTY_REGION_FEATURES_OUTPUT_FILENAME,
    AMR_REGION_FEATURES_OUTPUT_FILENAME,
    ROR_REGION_FEATURES_OUTPUT_FILENAME,
    STATE_REGION_FEATURES_OUTPUT_FILENAME,
    COUNTY_CODE,
    AMR_CODE,
    ROR_CODE,
    STATE_CODE,
    REGION_METADATA_COLUMNS,
)

from .region_selector import RegionSelector
from .feature_utils import classify_columns


@dataclass
class RegionFeatures:
    """Container for region feature data."""
    region_codes: pd.DataFrame  # DataFrame with region_code, region_type columns
    data: pd.DataFrame  # Single DataFrame with all columns (features, metadata, targets)
    feature_columns: List[str]  # List of feature column names
    metadata_columns: List[str]  # List of metadata column names
    target_columns: List[str]  # List of target column names


class RegionFeatureBuilder:
    """
    Builder class for generating node features for regions.
    
    Loads region feature data from CSV files (county, amr, ror, state levels) and
    generates node features based on region selection for a given date.
    """
    
    # Mapping from region type to region code column name
    REGION_CODE_COLUMNS = {
        "county": COUNTY_CODE,
        "amr": AMR_CODE,
        "ror": ROR_CODE,
        "state": STATE_CODE,
    }
    
    def __init__(
        self,
        county_features_path: Optional[Path] = None,
        amr_features_path: Optional[Path] = None,
        ror_features_path: Optional[Path] = None,
        state_features_path: Optional[Path] = None,
    ):
        """
        Initialize the RegionFeatureBuilder.
        
        Args:
            county_features_path: Path to county region features CSV.
                                 Defaults to data/output/region_features/county_region_features.csv
            amr_features_path: Path to AMR region features CSV.
                              Defaults to data/output/region_features/amr_region_features.csv
            ror_features_path: Path to ROR region features CSV.
                              Defaults to data/output/region_features/ror_region_features.csv
            state_features_path: Path to state region features CSV.
                                Defaults to data/output/region_features/state_region_features.csv
        """
        if county_features_path is None:
            county_features_path = REGION_FEATURES_OUTPUT_PATH / COUNTY_REGION_FEATURES_OUTPUT_FILENAME
        if amr_features_path is None:
            amr_features_path = REGION_FEATURES_OUTPUT_PATH / AMR_REGION_FEATURES_OUTPUT_FILENAME
        if ror_features_path is None:
            ror_features_path = REGION_FEATURES_OUTPUT_PATH / ROR_REGION_FEATURES_OUTPUT_FILENAME
        if state_features_path is None:
            state_features_path = REGION_FEATURES_OUTPUT_PATH / STATE_REGION_FEATURES_OUTPUT_FILENAME
        
        self._paths = {
            "county": county_features_path,
            "amr": amr_features_path,
            "ror": ror_features_path,
            "state": state_features_path,
        }
        
        # Lazy-loaded DataFrames
        self._dataframes = {}
    
    def _load_region_data(self, region_type: str) -> pd.DataFrame:
        """
        Lazy load region feature data for a specific region type.
        
        Args:
            region_type: One of 'county', 'amr', 'ror', 'state'.
        
        Returns:
            DataFrame with region features.
        """
        if region_type not in self._dataframes:
            path = self._paths[region_type]
            if not path.exists():
                raise FileNotFoundError(f"Region features file not found: {path}")
            
            df = pd.read_csv(path)
            
            # Ensure the region code column is integer
            code_col = self.REGION_CODE_COLUMNS[region_type]
            if code_col in df.columns:
                df[code_col] = df[code_col].astype(int)
            
            self._dataframes[region_type] = df
        
        return self._dataframes[region_type]
    
    def generate_region_features(
        self,
        region_config: RegionSelector,
        date: str
    ) -> RegionFeatures:
        """
        Generate region features for a specific date.
        
        Args:
            region_config: RegionSelector instance with the current region selection.
            date: Date string in YYYY-MM-DD format (matching day_idx column).
        
        Returns:
            RegionFeatures dataclass containing:
            - region_codes: DataFrame with region_code, region_type columns
            - data: Single DataFrame with all columns (features, metadata, targets)
            - feature_columns: List of feature column names
            - metadata_columns: List of metadata column names
            - target_columns: List of target column names
        """
        selected_regions = region_config.get_selected_regions()
        assert selected_regions is not None, "No regions selected"
        
        
        region_features_list = []
        
        for region_type, region_codes in selected_regions.items():
            if not region_codes:
                continue
            
            df = self._load_region_data(region_type)
            code_col = self.REGION_CODE_COLUMNS[region_type]

            mask = (
                (df['day_idx'] == date) &
                (df[code_col].isin(region_codes))
            )
            filtered_df = df[mask].copy()
            
            if len(filtered_df) == 0:
                raise ValueError(f"No data found for region {region_type} on date {date}")
            
            filtered_df['region_code'] = filtered_df[code_col]
            filtered_df['region_type'] = region_type
            
            region_features_list.append(filtered_df)
        
        assert len(region_features_list) > 0, "No region features found"
        
        combined_df = pd.concat(region_features_list, ignore_index=True)

        all_columns = [col for col in combined_df.columns
                       if col not in ['region_code', 'region_type']]
        feature_cols, metadata_cols, target_cols = classify_columns(
            all_columns,
            REGION_METADATA_COLUMNS,
            combined_df
        )
        
        region_codes_df = combined_df[['region_code', 'region_type']].copy()

        data_columns = [col for col in combined_df.columns
                       if col not in ['region_code', 'region_type']]
        data_df = combined_df[data_columns].copy()
        
        existing_feature_cols = [c for c in feature_cols if c in combined_df.columns]
        existing_metadata_cols = [c for c in metadata_cols if c in combined_df.columns]
        existing_target_cols = [c for c in target_cols if c in combined_df.columns]
        
        return RegionFeatures(
            region_codes=region_codes_df,
            data=data_df,
            feature_columns=existing_feature_cols,
            metadata_columns=existing_metadata_cols,
            target_columns=existing_target_cols,
        )

