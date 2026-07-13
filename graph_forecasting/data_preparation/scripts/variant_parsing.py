# %%
import pandas as pd
import sys
import os
from pathlib import Path

# Add project root to path for imports
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))

from config import (
    RAW_SEQUENCE_DATA_PATH,
    REGION_MAPPING_CSV_PATH,
    VARIANT_AGGREGATED_DIR,
    EPI_REPORTING_COUNTY_CODE_COL,
    EPI_REPORTING_COUNTY_COL,
    EPI_REPORTING_STATE_COL,
    LINEAGE_COL,
    CALENDAR_YEAR_WEEK_COL,
    COUNTY_CODE,
    COUNTY_NAME,
    AMR_CODE,
    AMR_NAME,
    ROR_CODE,
    ROR_NAME,
    STATE_CODE,
    STATE_NAME,
    COUNTRY_CODE,
    COUNTRY_NAME,
    COUNTRY_CODE_VALUE,
    COUNTRY_NAME_VALUE,
    COUNTY_AGGREGATED_VARIANT_DATA_FILENAME,
    AMR_AGGREGATED_VARIANT_DATA_FILENAME,
    ROR_AGGREGATED_VARIANT_DATA_FILENAME,
    STATE_AGGREGATED_VARIANT_DATA_FILENAME,
    COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME,
    VARIANT_DATA_PROCESSING_SUMMARY_FILENAME
)

def aggregate_variant_data(variant_df, region_mapping_df):
    """
    Aggregates variant data by region, lineage, and date.
    For state-level aggregation, uses EPI.REPORTING_STATE directly from variant data.
    """
    print("Aggregating variant data...")

    if not VARIANT_AGGREGATED_DIR.exists():
        print(f"Creating output directory: {VARIANT_AGGREGATED_DIR}")
        VARIANT_AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure join keys are strings
    variant_df[EPI_REPORTING_COUNTY_CODE_COL] = variant_df[EPI_REPORTING_COUNTY_CODE_COL].astype(str)
    region_mapping_df[COUNTY_CODE] = region_mapping_df[COUNTY_CODE].astype(str)
    
    # Normalize county codes: handle NaN, convert to string, remove first leading zero
    variant_county_codes = variant_df[EPI_REPORTING_COUNTY_CODE_COL].copy()
    
    variant_county_codes = variant_county_codes.astype(str)
    
    # Replace '<NA>' strings with None
    variant_county_codes = variant_county_codes.replace({'<NA>': None})

    # Non-NA only: strip whitespace and drop one leading zero
    mask_not_na = variant_county_codes.notna()
    variant_county_codes.loc[mask_not_na] = variant_county_codes.loc[mask_not_na].str.strip()
    variant_county_codes.loc[mask_not_na] = variant_county_codes.loc[mask_not_na].str.replace(r'^0', '', n=1, regex=True)
    
    variant_df[EPI_REPORTING_COUNTY_CODE_COL] = variant_county_codes
    
    region_mapping_df[COUNTY_CODE] = region_mapping_df[COUNTY_CODE].astype(str)
    

    merged_df = variant_df.merge(
        region_mapping_df, 
        left_on=EPI_REPORTING_COUNTY_CODE_COL, 
        right_on=COUNTY_CODE, 
        how='left'
    )
    
    # Assert that all records with a county code found a match
    # Note: This excludes records where county code was originally NaN
    unmatched_mask = (variant_df[EPI_REPORTING_COUNTY_CODE_COL].notna()) & (merged_df[COUNTY_CODE].isna())
    if unmatched_mask.any():
        unmatched_codes = variant_df.loc[unmatched_mask, EPI_REPORTING_COUNTY_CODE_COL].unique()
        error_msg = (f"Found {unmatched_mask.sum()} records with county codes that don't match region mapping.\n"
                     f"Unique unmatched codes (first 20): {unmatched_codes[:20]}")
        raise AssertionError(error_msg)

    summary_stats = []
    
    # EPI.REPORTING_STATE holds state names; map them to STATE_CODE
    state_mapping = region_mapping_df[[STATE_CODE, STATE_NAME]].drop_duplicates()

    # Merge so state-level agg can use variant_df directly (all sequences) with state codes
    variant_df_with_states = variant_df.merge(
        state_mapping,
        left_on=EPI_REPORTING_STATE_COL,
        right_on=STATE_NAME,
        how='left'
    )
    
    # Define aggregation levels with their corresponding output filenames
    # For county, AMR, ROR: use merged_df with region mapping
    # For state: use variant_df_with_states directly with EPI.REPORTING_STATE (name) and STATE_CODE (code)
    # For country: use variant_df directly (aggregate all data without region grouping)
    levels = [
        ('county', COUNTY_CODE, COUNTY_NAME, merged_df, COUNTY_AGGREGATED_VARIANT_DATA_FILENAME),
        ('amr', AMR_CODE, AMR_NAME, merged_df, AMR_AGGREGATED_VARIANT_DATA_FILENAME),
        ('ror', ROR_CODE, ROR_NAME, merged_df, ROR_AGGREGATED_VARIANT_DATA_FILENAME),
        ('state', STATE_CODE, EPI_REPORTING_STATE_COL, variant_df_with_states, STATE_AGGREGATED_VARIANT_DATA_FILENAME),
        ('country', COUNTRY_CODE, COUNTRY_NAME, variant_df, COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME)
    ]
    
    for level_name, region_col, region_name, df_to_use, output_filename in levels:
        print(f"\nProcessing {level_name} level (column: {region_col})...")
        
        if level_name == 'country':
            # Country-level: aggregate all data without region grouping
            valid_mask = (
                df_to_use[LINEAGE_COL].notna() & 
                df_to_use[CALENDAR_YEAR_WEEK_COL].notna()
            )
            df_subset = df_to_use.loc[valid_mask].copy()
            
            assert not df_subset.empty, "No valid data found for country level."
            
            # Group by lineage and date only (no region)
            aggregated_df = df_subset.groupby(
                [LINEAGE_COL, CALENDAR_YEAR_WEEK_COL]
            ).size().reset_index(name='count')
            
            # Add constant region columns for country
            aggregated_df['region'] = COUNTRY_CODE_VALUE
            aggregated_df['region_name'] = COUNTRY_NAME_VALUE
            aggregated_df['region_level'] = level_name
            
        else:
            valid_mask = (
                df_to_use[region_col].notna() & 
                df_to_use[LINEAGE_COL].notna() & 
                df_to_use[CALENDAR_YEAR_WEEK_COL].notna()
            )
            
            df_subset = df_to_use.loc[valid_mask].copy()
            
            assert not df_subset.empty, "No valid data found for {level_name} level."
                
            aggregated_df = df_subset.groupby(
                [region_col, region_name, LINEAGE_COL, CALENDAR_YEAR_WEEK_COL]
            ).size().reset_index(name='count')
            
            aggregated_df = aggregated_df.rename(columns={region_col: 'region', region_name: 'region_name'})

            aggregated_df['region_level'] = level_name
            
        # Reorder columns: region, region_level, region_name, lineage, CALENDAR_YEAR_WEEK, count
        aggregated_df = aggregated_df[['region', 'region_level', 'region_name', LINEAGE_COL, CALENDAR_YEAR_WEEK_COL, 'count']]
        
        output_path = VARIANT_AGGREGATED_DIR / output_filename
        print(f"Saving {len(aggregated_df)} aggregated rows to {output_path}")
        aggregated_df.to_csv(output_path, index=False)

        if level_name == 'country':
            summary_stats.append({
                'region_level': level_name,
                'region_name': region_name,
                'total_records_aggregated': len(aggregated_df),
                'total_sequences_covered': df_subset.shape[0],
                'unique_regions_covered': 1  # Country is single region
            })
        else:
            summary_stats.append({
                'region_level': level_name,
                'region_name': region_name,
                'total_records_aggregated': len(aggregated_df),
                'total_sequences_covered': df_subset.shape[0],
                'unique_regions_covered': df_subset[region_col].nunique()
            })

    summary_df = pd.DataFrame(summary_stats)
    summary_path = VARIANT_AGGREGATED_DIR / VARIANT_DATA_PROCESSING_SUMMARY_FILENAME
    print(f"\nSaving data processing summary to {summary_path}")
    print(summary_df)
    summary_df.to_csv(summary_path, index=False)


def parse_variant_data():
    """
    Reads the raw variant data and performs parsing/cleaning operations.
    - Consolidates Berlin districts (11001-11012) into a single Berlin entity (11000).
    """
    print("Starting variant data parsing...")
    print(f"Reading variant data from {RAW_SEQUENCE_DATA_PATH}")
    
    try:
        variant_df = pd.read_parquet(RAW_SEQUENCE_DATA_PATH)
    except ImportError:
        print("Error: pyarrow or fastparquet is required to read parquet files.")
        return None

    # RKI reports Berlin as separate districts (11001-11012); consolidate into one Berlin county (11000).
    
    berlin_districts = [
        '11001', '11002', '11003', '11004', '11005', '11006', 
        '11007', '11008', '11009', '11010', '11011', '11012'
    ]
    
    variant_df[EPI_REPORTING_COUNTY_CODE_COL] = variant_df[EPI_REPORTING_COUNTY_CODE_COL].astype(str)
    
    berlin_mask = variant_df[EPI_REPORTING_COUNTY_CODE_COL].isin(berlin_districts)
    
    if berlin_mask.any():
        print(f"Found {berlin_mask.sum()} records for Berlin districts. Consolidating to 11000...")

        variant_df.loc[berlin_mask, EPI_REPORTING_COUNTY_CODE_COL] = '11000'
        variant_df.loc[berlin_mask, EPI_REPORTING_COUNTY_COL] = 'Berlin'
        
        print("Berlin consolidation complete.")
    else:
        print("No Berlin district records found to consolidate.")

    return variant_df

def load_region_mapping():
    print(f"Reading region mapping from {REGION_MAPPING_CSV_PATH}")
    if not REGION_MAPPING_CSV_PATH.exists():
        raise FileNotFoundError(f"Region mapping file not found at {REGION_MAPPING_CSV_PATH}. Run region_parsing.py first.")
    return pd.read_csv(REGION_MAPPING_CSV_PATH, dtype=str) # Read as string to preserve leading zeros if any (though we stripped them)

if __name__ == "__main__":
    variant_df = parse_variant_data()
    assert variant_df is not None, "Variant data parsing failed"

    region_mapping_df = load_region_mapping()
    assert region_mapping_df is not None, "Region mapping loading failed"

    aggregate_variant_data(variant_df, region_mapping_df)

# %%
