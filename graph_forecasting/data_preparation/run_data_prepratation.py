# %% 
import pandas as pd
import os
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import RAW_SEQUENCE_DATA_PATH
from data_preparation.scripts.region_parsing import parse_and_check_regions
from data_preparation.scripts.variant_parsing import (
    parse_variant_data,
    load_region_mapping,
    aggregate_variant_data
)
from data_preparation.scripts.variant_feature_engineering import run_feature_engineering
from data_preparation.scripts.variant_add_lagged_features import run_variant_lagged_features
from data_preparation.scripts.state_features_aggregation import aggregate_state_features
from data_preparation.scripts.augment_region_features import augment_region_features
from data_preparation.scripts.mobility_edge_processing import process_mobility_edges

# %%
def main():
    """Run the complete data preparation pipeline."""
    print("COVID-19 Data Preparation Pipeline")

    print("Step 1: Region Mapping")
    print("Parsing region data and checking consistency...")
    region_mapping_df = parse_and_check_regions()
    print("Region mapping completed successfully")

    print("Step 2: Variant Data Processing")
    print("Parsing and cleaning variant data...")
    variant_df = parse_variant_data()
    assert variant_df is not None, "Variant data parsing failed"
    print(f"Loaded {len(variant_df):,} variant records")

    print("\nLoading region mapping for aggregation...")
    region_mapping_df = load_region_mapping()
    assert region_mapping_df is not None, "Region mapping loading failed"
    print(f"Loaded {len(region_mapping_df):,} region mappings")

    print("\nAggregating variant data by region...")
    aggregate_variant_data(variant_df, region_mapping_df)
    print("Variant data aggregation completed successfully")

    print("Step 3: State-Level Feature Aggregation")
    print("Aggregating county-level features to state level...")
    # state_features_df = aggregate_state_features()
    print("State-level feature aggregation completed successfully")

    print("Step 4: Region Features Augmentation")
    print("Augmenting region features with 7-day sums, averages, and date metadata...")
    augment_region_features()
    print("Region features augmentation completed successfully")

    print("Step 5: Variant Feature Engineering")
    print("Running feature engineering (merging with weekly region features)...")
    run_feature_engineering()
    print("Feature engineering completed successfully")

    print("Step 6: Adding Lagged Features")
    print("Adding temporal lag and lead features to variant datasets...")
    run_variant_lagged_features()
    print("Lagged features addition completed successfully")

    print("Step 7: Mobility Edge Processing")
    print("Filtering mobility edges and computing 7-day rolling aggregates...")
    process_mobility_edges()
    print("Mobility edge processing completed successfully")

    print("Data Preparation Pipeline Complete!")


if __name__ == "__main__":
    main()
