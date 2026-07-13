"""
VariantFeatureBuilder class for generating node features for variants.

The VariantFeatureBuilder loads variant feature data from country-level CSV file 
and generates node features for variants based on a given date.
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
    VARIANT_FEATURES_LAGGED_PATH,
    COUNTRY_FEATURES_FILENAME,
    VARIANT_METADATA_COLUMNS,
    VARIANT_UNLAGGED_FEATURE_COLUMNS,
)

from .feature_utils import classify_columns, get_target_sunday


@dataclass
class VariantFeatures:
    """Container for variant feature data."""
    variant_ids: pd.DataFrame  # DataFrame with variant column
    data: pd.DataFrame  # Single DataFrame with all columns (features, metadata, targets)
    feature_columns: List[str]  # List of feature column names
    metadata_columns: List[str]  # List of metadata column names
    target_columns: List[str]  # List of target column names


class VariantFeatureBuilder:
    """
    Builder class for generating node features for variants.
    
    Loads variant feature data from country-level CSV file and generates
    node features for all variants present on a given date.
    
    Variant features are weekly and aligned to Sundays.
    """
    
    def __init__(
        self,
        country_features_path: Optional[Path] = None,
    ):
        """
        Initialize the VariantFeatureBuilder.
        
        Args:
            country_features_path: Path to country-level variant features CSV.
                                  Defaults to data/output/variant_features_lagged/country_features.csv
        """
        if country_features_path is None:
            country_features_path = VARIANT_FEATURES_LAGGED_PATH / COUNTRY_FEATURES_FILENAME
        
        if not country_features_path.exists():
            raise FileNotFoundError(f"Country variant features file not found: {country_features_path}")
        
        self.variant_df = pd.read_csv(country_features_path)

        # datetime enables efficient date filtering
        self.variant_df['date'] = pd.to_datetime(self.variant_df['date'])

        # Variant features are weekly; shift Monday dates to the Sunday of that week
        self.variant_df['date'] = self.variant_df['date'] + pd.Timedelta(days=6)
    
    def generate_variant_features(
        self,
        date: str
    ) -> VariantFeatures:
        """
        Generate variant features for a specific date.
        
        Variant features are weekly and always come in on Sundays. The function returns
        the latest available week's data:
        - If the given date is Sunday, return that week's data
        - If the given date is Monday-Saturday, return the previous week's data
        
        Args:
            date: Date string in YYYY-MM-DD format.
        
        Returns:
            VariantFeatures dataclass containing:
            - variant_ids: DataFrame with variant column
            - data: Single DataFrame with all columns (features, metadata, targets)
            - feature_columns: List of feature column names
            - metadata_columns: List of metadata column names
            - target_columns: List of target column names
        """
        target_sunday = get_target_sunday(date)

        variant_filtered = self.variant_df[
            self.variant_df['date'] == target_sunday
        ].copy()

        if len(variant_filtered) == 0:
            return VariantFeatures(
                variant_ids=pd.DataFrame(columns=['variant']),
                data=pd.DataFrame(),
                feature_columns=[],
                metadata_columns=[],
                target_columns=[],
            )
        
        # Rename lineage to variant for consistency
        variant_filtered = variant_filtered.rename(columns={'lineage': 'variant'})
        
        # Exclude 'variant' (the node id) from classification
        all_columns = [col for col in variant_filtered.columns if col != 'variant']
        feature_cols, metadata_cols, target_cols = classify_columns(
            all_columns,
            VARIANT_METADATA_COLUMNS,
            variant_filtered,
            VARIANT_UNLAGGED_FEATURE_COLUMNS
        )
        
        variant_ids_df = variant_filtered[['variant']].copy()

        data_columns = [col for col in variant_filtered.columns if col != 'variant']
        data_df = variant_filtered[data_columns].copy()

        existing_feature_cols = [c for c in feature_cols if c in variant_filtered.columns]
        existing_metadata_cols = [c for c in metadata_cols if c in variant_filtered.columns]
        existing_target_cols = [c for c in target_cols if c in variant_filtered.columns]
        
        return VariantFeatures(
            variant_ids=variant_ids_df,
            data=data_df,
            feature_columns=existing_feature_cols,
            metadata_columns=existing_metadata_cols,
            target_columns=existing_target_cols,
        )
    
    def get_unique_variants(self, date: str) -> List[str]:
        """
        Get the list of unique variants present on a given date.
        
        Args:
            date: Date string in YYYY-MM-DD format.
        
        Returns:
            List of unique variant names.
        """
        target_sunday = get_target_sunday(date)
        
        variant_filtered = self.variant_df[
            self.variant_df['date'] == target_sunday
        ]
        
        return variant_filtered['lineage'].unique().tolist()

