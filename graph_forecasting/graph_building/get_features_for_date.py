#!/usr/bin/env python3
"""
Script to get region and variant features for a given date.

Usage:
    python get_features_for_date.py <date>

Example:
    python get_features_for_date.py 2022-01-15
"""

import sys
from pathlib import Path
import pandas as pd

# Add parent directory to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from utilities.region_feature_builder import RegionFeatureBuilder
from utilities.variant_feature_builder import VariantFeatureBuilder
from utilities.region_selector import RegionSelector


def get_features_for_date(date: str, region_selection: dict = None):
    """
    Get region and variant features for a given date.

    Args:
        date: Date string in YYYY-MM-DD format.
        region_selection: Optional dict with region selection.
                         If None, uses a default selection of a few counties.

    Returns:
        Tuple of (region_features, variant_features)
    """
    if region_selection is None:
        region_selection = {
            "state": [1, 2, 3]  # Example counties
        }

    region_selector = RegionSelector(region_selection=region_selection)

    region_builder = RegionFeatureBuilder()
    variant_builder = VariantFeatureBuilder()

    print(f"Getting region features for date: {date}")
    region_features = region_builder.generate_region_features(region_selector, date)

    print(f"Getting variant features for date: {date}")
    variant_features = variant_builder.generate_variant_features(date)

    return region_features, variant_features


def print_features_summary(region_features, variant_features, date: str):
    """Print a summary of the features."""
    print(f"FEATURE SUMMARY FOR DATE: {date}")

    print("\n--- REGION FEATURES ---")
    print(f"Number of regions: {len(region_features.region_codes)}")
    if len(region_features.region_codes) > 0:
        print("\nRegion codes and types:")
        print(region_features.region_codes.to_string(index=False))

        print(f"\nData shape: {region_features.data.shape}")
        print(f"Total columns: {len(region_features.data.columns)}")

        print(f"\nColumn breakdown:")
        print(f"  - Feature columns: {len(region_features.feature_columns)}")
        print(f"  - Metadata columns: {len(region_features.metadata_columns)}")
        print(f"  - Target columns: {len(region_features.target_columns)}")

        if len(region_features.feature_columns) > 0:
            print(f"\nSample feature columns (first {min(5, len(region_features.feature_columns))}):")
            sample_feature_cols = region_features.feature_columns[:5]
            feature_data = pd.concat([
                region_features.region_codes,
                region_features.data[sample_feature_cols]
            ], axis=1)
            print(feature_data.to_string(index=False))

        if len(region_features.metadata_columns) > 0:
            print(f"\nSample metadata columns (first {min(5, len(region_features.metadata_columns))}):")
            sample_metadata_cols = region_features.metadata_columns[:5]
            metadata_data = pd.concat([
                region_features.region_codes,
                region_features.data[sample_metadata_cols]
            ], axis=1)
            print(metadata_data.to_string(index=False))

        if len(region_features.target_columns) > 0:
            print(f"\nSample target columns (first {min(5, len(region_features.target_columns))}):")
            sample_target_cols = region_features.target_columns[:5]
            target_data = pd.concat([
                region_features.region_codes,
                region_features.data[sample_target_cols]
            ], axis=1)
            print(target_data.to_string(index=False))

    else:
        print("No region features found.")
    return
    print("\n--- VARIANT FEATURES ---")
    print(f"Number of variants: {len(variant_features.variant_ids)}")
    if len(variant_features.variant_ids) > 0:
        print("\nVariant IDs:")
        print(variant_features.variant_ids.to_string(index=False))

        print(f"\nData shape: {variant_features.data.shape}")
        print(f"Total columns: {len(variant_features.data.columns)}")

        print(f"\nColumn breakdown:")
        print(f"  - Feature columns: {len(variant_features.feature_columns)}")
        print(f"  - Metadata columns: {len(variant_features.metadata_columns)}")
        print(f"  - Target columns: {len(variant_features.target_columns)}")

        if len(variant_features.feature_columns) > 0:
            print(f"\nSample feature columns (first {min(5, len(variant_features.feature_columns))}):")
            sample_feature_cols = variant_features.feature_columns[:5]
            feature_data = pd.concat([
                variant_features.variant_ids,
                variant_features.data[sample_feature_cols]
            ], axis=1)
            print(feature_data.to_string(index=False))

        if len(variant_features.metadata_columns) > 0:
            print(f"\nSample metadata columns (first {min(5, len(variant_features.metadata_columns))}):")
            sample_metadata_cols = variant_features.metadata_columns[:5]
            metadata_data = pd.concat([
                variant_features.variant_ids,
                variant_features.data[sample_metadata_cols]
            ], axis=1)
            print(metadata_data.to_string(index=False))

        if len(variant_features.target_columns) > 0:
            print(f"\nSample target columns (first {min(5, len(variant_features.target_columns))}):")
            sample_target_cols = variant_features.target_columns[:5]
            target_data = pd.concat([
                variant_features.variant_ids,
                variant_features.data[sample_target_cols]
            ], axis=1)
            print(target_data.to_string(index=False))

        print(f"\nAll feature columns ({len(variant_features.feature_columns)}):")
        for i, col in enumerate(variant_features.feature_columns, 1):
            print(f"  {i:3d}. {col}")

        if len(variant_features.target_columns) > 0:
            print(f"\nAll target columns ({len(variant_features.target_columns)}):")
            for i, col in enumerate(variant_features.target_columns, 1):
                print(f"  {i:3d}. {col}")
    else:
        print("No variant features found.")


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python get_features_for_date.py <date>")
        print("Example: python get_features_for_date.py 2022-01-15")
        sys.exit(1)

    date = sys.argv[1]

    # TODO: allow custom region selection via command line
    region_selection = None

    try:
        region_features, variant_features = get_features_for_date(date, region_selection)

        print_features_summary(region_features, variant_features, date)

        # Return features for use when imported as a module
        return region_features, variant_features

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
