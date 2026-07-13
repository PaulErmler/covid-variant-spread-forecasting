# %%
import pandas as pd
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))

from config import (
    VARIANT_AGGREGATED_DIR,
    VARIANT_FEATURES_PATH,
    VARIANT_FEATURE_WINDOW_SIZE,
    PREVALENCE_CONSTANT,
    MAX_LOGIT_VALUE,
    VARIANT_DATA_START_DATE,
    VARIANT_DATA_END_DATE,
    COUNTY_AGGREGATED_VARIANT_DATA_FILENAME,
    AMR_AGGREGATED_VARIANT_DATA_FILENAME,
    ROR_AGGREGATED_VARIANT_DATA_FILENAME,
    STATE_AGGREGATED_VARIANT_DATA_FILENAME,
    COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME,
    COUNTY_FEATURES_FILENAME,
    AMR_FEATURES_FILENAME,
    ROR_FEATURES_FILENAME,
    STATE_FEATURES_FILENAME,
    COUNTRY_FEATURES_FILENAME,
    LINEAGE_COL,
    CALENDAR_YEAR_WEEK_COL,
    REGION_FEATURES_OUTPUT_PATH,
    COUNTY_REGION_FEATURES_OUTPUT_FILENAME,
    AMR_REGION_FEATURES_OUTPUT_FILENAME,
    ROR_REGION_FEATURES_OUTPUT_FILENAME,
    STATE_REGION_FEATURES_OUTPUT_FILENAME,
    COUNTRY_REGION_FEATURES_OUTPUT_FILENAME,
    COUNTY_CODE,
    AMR_CODE,
    ROR_CODE,
    STATE_CODE,
    COUNTRY_CODE,
    NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL,
    NEWLY_INFECTED_COL,
    NEWLY_INFECTED_7D_SUM_COL,
    NEWLY_INFECTED_7D_SUM_NORM_COL
)

tqdm.pandas(desc="Processing rows")

def add_zero_count_rows(df, window_size):
    """
    Adds zero-count rows for trailing weeks after each variant's last appearance
    AND fills gaps between appearances.
    
    For each variant in each region:
    - Fills gaps between consecutive appearances (up to window_size weeks)
    - Adds (window_size - 1) zero-count rows after the last appearance
    
    This ensures moving averages correctly taper to zero when variants disappear
    and that gaps are filled for proper rolling window calculations.
    
    Args:
        df: DataFrame with columns ['region', 'lineage', 'date', 'count']
        window_size: Number of weeks for the moving window
        
    Returns:
        DataFrame with zero-count rows added, sorted by ['region', 'lineage', 'date']
    """
    # Create a set of existing (region, lineage, date) combinations for fast lookup
    existing_keys = set(zip(df['region'], df['lineage'], df['date']))
    
    df['is_filled'] = False

    zero_rows_data = []

    for (region, lineage), group_df in df.groupby(['region', 'lineage']):
        group_df = group_df.sort_values('date')
        dates = group_df['date'].values

        # First row is the template for non-varying columns of the zero rows.
        template_row = group_df.iloc[0].copy()
        template_row['count'] = 0
        template_row['is_filled'] = True

        # Fill gaps between consecutive appearances
        for i in range(len(dates) - 1):
            current_date = dates[i]
            next_date = dates[i + 1]
            weeks_gap = (next_date - current_date).astype('timedelta64[D]').astype(int) // 7

            # Fill gaps up to window_size weeks
            gap_rows = []
            for week_offset in range(1, min(weeks_gap, window_size)):
                gap_date = current_date + pd.DateOffset(weeks=week_offset)
                if (region, lineage, gap_date) not in existing_keys:
                    row = template_row.copy()
                    row['date'] = gap_date
                    gap_rows.append(row.to_dict())
            zero_rows_data.extend(gap_rows)

        # Add trailing zeros after last appearance 
        last_date = dates[-1]
        trailing_rows = []
        for i in range(1, window_size):
            trailing_date = last_date + pd.DateOffset(weeks=i)
            if (region, lineage, trailing_date) not in existing_keys:
                row = template_row.copy()
                row['date'] = trailing_date
                trailing_rows.append(row.to_dict())
        zero_rows_data.extend(trailing_rows)

    if zero_rows_data:
        zero_rows_df = pd.DataFrame(zero_rows_data)
        df = pd.concat([df, zero_rows_df], ignore_index=True)

    # Re-sort by date to ensure correct order for rolling calculations
    df = df.sort_values(by=['region', 'lineage', 'date'])

    # Fill CALENDAR_YEAR_WEEK for the new rows if column exists.
    if 'CALENDAR_YEAR_WEEK' in df.columns:
        iso = df['date'].dt.isocalendar()
        df['CALENDAR_YEAR_WEEK'] = (
            iso['year'].astype(str) + '-' + iso['week'].astype(str).str.zfill(2)
        )
    
    return df

def calculate_moving_count(df, window_size):
    """
    Calculates moving sum of counts for each variant in each region.
    Assumes df is sorted by ['region', 'lineage', 'date'].
    """
    # Rolling directly on the grouped Series is faster than a lambda transform.
    df['moving_count'] = df.groupby(['region', 'lineage'])['count'].rolling(
        window=window_size, min_periods=1
    ).sum().reset_index(level=[0, 1], drop=True)
    return df

def calculate_region_variant_count(df):
    """
    Calculates the sum of moving counts for all variants in each region-date.
    
    This feature represents the total variant activity in a region at a given date,
    summing across all variants. It's the same value for all variant edges from
    the same region-date.
    
    Args:
        df: DataFrame with columns ['region', 'date', 'moving_count']
        
    Returns:
        DataFrame with added 'region_variant_count' column
    """
    df['region_variant_count'] = df.groupby(['region', 'date'])['moving_count'].transform('sum')
    assert df['region_variant_count'].isna().sum() == 0, "region_variant_count is NaN"
    assert (df['region_variant_count'] >= 0).all(), "region_variant_count must be non-negative"
    return df

def calculate_moving_max_features(df, window_size):
    """
    Calculate moving max features over a rolling window.
    
    For each variant in each region, computes:
    - moving_max_moving_count: max moving_count over last window_size weeks
    - moving_max_region_variant_count: max region_variant_count over last window_size weeks
    - moving_max_proportion: max proportion over last window_size weeks
    
    Args:
        df: DataFrame with columns ['region', 'lineage', 'date', 'moving_count', 
                                     'region_variant_count', 'proportion']
        window_size: Number of weeks for the rolling window
        
    Returns:
        DataFrame with added moving_max columns
    """
    # Sort by region, lineage, date for proper rolling calculation
    df = df.sort_values(by=['region', 'lineage', 'date'])

    for base_col, new_col in [
        ('moving_count', 'moving_max_moving_count'),
        ('region_variant_count', 'moving_max_region_variant_count'),
        ('proportion', 'moving_max_proportion')
    ]:
        df[new_col] = df.groupby(['region', 'lineage'])[base_col].rolling(
            window=window_size, min_periods=1
        ).max().reset_index(level=[0, 1], drop=True)

    assert df['moving_max_moving_count'].isna().sum() == 0, "moving_max_moving_count has NaN"
    assert df['moving_max_region_variant_count'].isna().sum() == 0, "moving_max_region_variant_count has NaN"
    assert df['moving_max_proportion'].isna().sum() == 0, "moving_max_proportion has NaN"
    assert (df['moving_max_moving_count'] >= 0).all(), "moving_max_moving_count must be non-negative"
    assert (df['moving_max_region_variant_count'] >= 0).all(), "moving_max_region_variant_count must be non-negative"
    assert (df['moving_max_proportion'] >= 0).all() and (df['moving_max_proportion'] <= 1).all(), "moving_max_proportion must be between 0 and 1"
    
    return df

def calculate_proportion(df):
    """Calculates proportion of each variant's moving count relative to the total."""
    region_date_totals = df.groupby(['region', 'date'])['moving_count'].transform('sum')
    df['proportion'] = df['moving_count'].div(region_date_totals)
    assert df['proportion'].min() >= 0 and df['proportion'].max() <= 1, "Proportion is not between 0 and 1"
    assert df['proportion'].isna().sum() == 0, "Proportion is NaN"
    return df

def calculate_prevalence(df):
    """Calculates prevalence relative to the most dominant other variant."""

    df['max_moving_count'] = df.groupby(['region', 'date'])['moving_count'].transform('max')

    top2_series = df.groupby(['region', 'date'])['moving_count'].nlargest(2)
    top2_df = top2_series.reset_index()

    # nth(1) gives the second largest per region-date, or NaN if only one value exists.
    second_max = top2_df.groupby(['region', 'date']).nth(1)[['region', 'date', 'moving_count']].rename(
        columns={'moving_count': 'second_max_moving_count'}
    )

    df = df.merge(second_max, on=['region', 'date'], how='left')

    # Single-variant region-dates (only one variant present).
    mask_single_variant = df.groupby(['region', 'date'])['moving_count'].transform('nunique') == 1

    mask_all_zero = df['max_moving_count'] == 0
    assert mask_all_zero.sum() == 0, "There are all zero values in max_moving_count"

    df['prevalence_denominator'] = df['max_moving_count'].where(
        df['moving_count'] != df['max_moving_count'],
        df['second_max_moving_count']
    )

    df['prevalence'] = np.minimum(df['moving_count'] / df['prevalence_denominator'], PREVALENCE_CONSTANT)

    # Single-variant cases have no competitor, so prevalence is capped directly.
    df.loc[mask_single_variant, 'prevalence'] = PREVALENCE_CONSTANT

    assert df['prevalence'].isna().sum() == 0, "Prevalence is NaN"

    df = df.drop(columns=['max_moving_count', 'second_max_moving_count', 'prevalence_denominator'])
    
    return df

def calculate_logit_proportion(df):
    """
    Calculates the logit of the variant proportion: log(p / (1 - p)).
    
    Special handling:
    - If proportion is 1.0, set logit to MAX_LOGIT_VALUE (upper cap)
    - Only the upper bound is capped (at MAX_LOGIT_VALUE); the lower tail is left
      uncapped so low-proportion structure is preserved.
    - Handles numerical instability for p near 0 by clipping proportion to [epsilon, 1.0]
    - Epsilon used only to avoid log(0)
    """
    epsilon = 1e-6

    # Copy to avoid mutating the original column if it is a view.
    proportions = df['proportion'].copy()

    logits = pd.Series(index=df.index, dtype=float)

    # Case 1: p = 1.0 -> MAX_LOGIT_VALUE
    mask_one = proportions >= 1.0
    logits[mask_one] = MAX_LOGIT_VALUE

    # Case 2: p < 1.0 -> compute logit
    mask_less_one = proportions < 1.0

    if mask_less_one.any():
        valid_props = proportions[mask_less_one]
        valid_props = valid_props.clip(lower=epsilon)

        logits[mask_less_one] = np.log(valid_props / (1.0 - valid_props))


        logits[mask_less_one] = logits[mask_less_one].clip(upper=MAX_LOGIT_VALUE)

    df['proportion_logit'] = logits
    return df

def calculate_infected_variant_metrics(df):
    """
    Calculates new variant metrics based on region features:
    - newly_infected_variant_proportion_scaled = log(newly_infected * proportion + 1)
    - newly_infected_7d_sum_norm_variant_proportion_scaled = log(newly_infected_7d_sum_norm * proportion + 1)
    
    Assumes 'proportion', NEWLY_INFECTED_COL, and NEWLY_INFECTED_7D_SUM_NORM_COL columns exist.
    """
    # Natural-log transform; the +1 inside log avoids log(0).
    df[NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL] = np.log(df[NEWLY_INFECTED_7D_SUM_COL] * df['proportion'] + 1)
    df[NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL] = np.log(df[NEWLY_INFECTED_7D_SUM_NORM_COL] * df['proportion'] + 1)
    
    return df


# Features for which we calculate max and time_since_max
MAX_FEATURES_TO_COMPUTE = [
    'moving_count',
    'proportion',
    'proportion_logit',
    'prevalence',
    NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL,
]


def calculate_max_and_time_since_max(df):
    """
    Calculates cumulative max features and time since max for each variant in each region.
    
    For each feature in MAX_FEATURES_TO_COMPUTE:
    - max_{feature}: The highest value this variant has ever reached (up to and including current date)
    - time_since_max_{feature}: Number of weeks since the variant reached this max value
    
    The data must be sorted by ['region', 'lineage', 'date'] before calling this function.
    
    Args:
        df: DataFrame with columns ['region', 'lineage', 'date'] and feature columns
        
    Returns:
        DataFrame with added max and time_since_max columns for each feature
    """
    # Ensure data is sorted by region, lineage, date
    df = df.sort_values(by=['region', 'lineage', 'date']).reset_index(drop=True)

    available_features = [f for f in MAX_FEATURES_TO_COMPUTE if f in df.columns]

    for feature in available_features:
        max_col = f'max_{feature}'
        time_since_max_col = f'time_since_max_{feature}'

        # Cumulative max via expanding window within each group.
        df[max_col] = df.groupby(['region', 'lineage'])[feature].transform(
            lambda x: x.expanding().max()
        )

        # Weeks since the current max was first achieved.
        time_since_max_values = np.zeros(len(df), dtype=int)
        for (region, lineage), group in df.groupby(['region', 'lineage']):
            feature_vals = group[feature].values
            max_vals = group[max_col].values
            dates = group['date'].values
            
            result = np.zeros(len(group), dtype=int)

            # Track the date when the current max was achieved.
            max_date = dates[0]

            for i in range(len(group)):
                # Value equals current max -> max was (re)achieved here.
                if feature_vals[i] == max_vals[i]:
                    max_date = dates[i]
                    result[i] = 0
                else:
                    days_diff = (dates[i] - max_date).astype('timedelta64[D]').astype(int)
                    result[i] = days_diff // 7

            time_since_max_values[group.index] = result

        df[time_since_max_col] = time_since_max_values

    # age_of_variant: weeks since the variant was first seen in this region.
    # Explicit iteration avoids pandas apply() returning a DataFrame.
    age_of_variant_values = np.zeros(len(df), dtype=int)
    for (region, lineage), group in df.groupby(['region', 'lineage']):
        dates = group['date'].values
        first_date = dates[0]

        days_diff = (dates - first_date).astype('timedelta64[D]').astype(int)
        result = days_diff // 7

        age_of_variant_values[group.index] = result
    
    df['age_of_variant'] = age_of_variant_values
    
    return df


def calculate_num_previous_occurrences(df):
    """
    Calculate the cumulative count of weeks each variant-region edge has existed.
    
    For each (region, lineage) combination, counts how many weeks this edge
    has appeared before the current week. The first occurrence has value 0,
    the second occurrence has value 1, etc.
    
    The data must be sorted by ['region', 'lineage', 'date'] before calling this function.
    
    Args:
        df: DataFrame with columns ['region', 'lineage', 'date']
        
    Returns:
        DataFrame with added 'num_previous_occurrences' column
    """
    # Ensure data is sorted by region, lineage, date
    df = df.sort_values(by=['region', 'lineage', 'date']).reset_index(drop=True)

    # cumcount is 0 for the first row per group, 1 for the second, etc.
    df['num_previous_occurrences'] = df.groupby(['region', 'lineage']).cumcount()
    
    return df


def generate_features_for_level(input_path, output_path, window_size, region_code=None):
    """
    Reads aggregated variant data, calculates moving sums and features, and saves the result.
    
    Args:
        input_path: Path to input CSV file
        output_path: Path to output CSV file
        window_size: Window size for moving calculations
        region_code: Code of the region level (e.g., 'amr', 'ror', 'state', 'county')
    """
    print(f"Generating features for {input_path.name}...")
    
    # 1. Read aggregated data
    print(f"  Reading data from {input_path.name}...")
    df = pd.read_csv(input_path)
    print(f"  Loaded {len(df):,} records")

    required_cols = ['region', 'lineage', 'CALENDAR_YEAR_WEEK', 'count']
    assert all(col in df.columns for col in required_cols), f"Input file {input_path.name} is missing required columns."

    # 2. Convert date column and sort
    df['date'] = pd.to_datetime(df[CALENDAR_YEAR_WEEK_COL] + '-1', format='%G-%V-%u')

    # Filter by date range
    start_date = pd.to_datetime(VARIANT_DATA_START_DATE + '-1', format='%G-%V-%u')
    end_date = pd.to_datetime(VARIANT_DATA_END_DATE + '-1', format='%G-%V-%u')
    
    initial_count = len(df)
    df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    filtered_count = len(df)
    
    if initial_count != filtered_count:
        print(f"  Filtered data: {initial_count:,} -> {filtered_count:,} records (date range: {VARIANT_DATA_START_DATE} to {VARIANT_DATA_END_DATE})")
    else:
        print(f"  All data within date range ({VARIANT_DATA_START_DATE} to {VARIANT_DATA_END_DATE})")
    
    df = df.sort_values(by=['region', 'lineage', 'date'])

    # --- Add zero-count data points after variant disappears ---
    print(f"  Adding zero-count rows for trailing weeks...")
    df = add_zero_count_rows(df, window_size)

    zero_count = len(df[df['count'] == 0])
    if zero_count > 0:
        print(f"  Added zero-count rows (total zeros in dataset: {zero_count:,})")
    else:
        print(f"  No zero-count rows needed (all trailing weeks already have data)")

    # 3. Calculate moving sum of counts for each variant in each region
    print(f"  Calculating moving sums (window={window_size} weeks)...")
    df = calculate_moving_count(df, window_size)
    print(f"  Moving sums calculated")

    # --- Merge Region Features ---
    region_features_map = {
        'county': (COUNTY_REGION_FEATURES_OUTPUT_FILENAME, COUNTY_CODE),
        'amr': (AMR_REGION_FEATURES_OUTPUT_FILENAME, AMR_CODE),
        'ror': (ROR_REGION_FEATURES_OUTPUT_FILENAME, ROR_CODE),
        'state': (STATE_REGION_FEATURES_OUTPUT_FILENAME, STATE_CODE),
        'country': (COUNTRY_REGION_FEATURES_OUTPUT_FILENAME, COUNTRY_CODE)
    }

    if region_code in region_features_map:
        feature_filename, region_id_col = region_features_map[region_code]
        region_features_path = REGION_FEATURES_OUTPUT_PATH / feature_filename
        

        print(f"  Reading region features from {region_features_path.name}...")
        assert region_features_path.exists(), f"Region features file not found: {region_features_path}"

        cols_to_read = [region_id_col, 'year-week', 'isSunday', 'newly_infected_7d_sum', 'newly_infected_7d_sum_norm']
        

        region_df = pd.read_csv(region_features_path, usecols=lambda c: c in cols_to_read)

        missing_cols = [c for c in cols_to_read if c not in region_df.columns]
        if missing_cols:
            raise KeyError(f"Missing columns in {region_features_path.name}: {missing_cols}")

        # Filter for Sundays
        region_df = region_df[region_df['isSunday'] == 1].copy()
        
        region_df = region_df.rename(columns={
            region_id_col: 'region',
            'year-week': CALENDAR_YEAR_WEEK_COL,
        })
        

        cols_to_keep = ['region', CALENDAR_YEAR_WEEK_COL, NEWLY_INFECTED_7D_SUM_COL, NEWLY_INFECTED_7D_SUM_NORM_COL]
        region_df = region_df[cols_to_keep]
        
        # Deduplicate region_df on merge keys to prevent duplicate rows in merge
        region_df = region_df.drop_duplicates(subset=['region', CALENDAR_YEAR_WEEK_COL], keep='first')
        
        print(f"  Merging region features (filtered to Sundays)...")
        df = df.merge(region_df, on=['region', CALENDAR_YEAR_WEEK_COL], how='left')

        missing_region_data = df[NEWLY_INFECTED_7D_SUM_COL].isna().sum()
        if missing_region_data > 0:
            print(f"  Warning: {missing_region_data:,} rows missing region features")

            missing_rows = df[df[NEWLY_INFECTED_7D_SUM_COL].isna()]
            print(f"  Sample of missing region-date combinations:")
            sample_missing = missing_rows[['region', CALENDAR_YEAR_WEEK_COL]].drop_duplicates().head(10)
            print(sample_missing.to_string())

            print(f"  Region features file has {len(region_df):,} rows")
            print(f"  Unique regions in region features: {region_df['region'].nunique()}")
            print(f"  Unique regions in variant data: {df['region'].nunique()}")
            print(f"  Date range in region features: {region_df[CALENDAR_YEAR_WEEK_COL].min()} to {region_df[CALENDAR_YEAR_WEEK_COL].max()}")
            print(f"  Date range in variant data: {df[CALENDAR_YEAR_WEEK_COL].min()} to {df[CALENDAR_YEAR_WEEK_COL].max()}")
            
            assert False, "There are missing region features"
        print(f"  Region features merged")
    else:
        print(f"  Warning: No region features mapping found for level '{region_code}'")

    # 4. Apply a list of feature calculation functions
    feature_functions = [
        ('region_variant_count', calculate_region_variant_count),
        ('proportion', calculate_proportion),
        ('moving_max_features', lambda df: calculate_moving_max_features(df, window_size)),
        ('logit_proportion', calculate_logit_proportion),
        ('prevalence', calculate_prevalence),
        ('infected_variant_metrics', calculate_infected_variant_metrics),
        ('max_and_time_since_max', calculate_max_and_time_since_max),
        ('num_previous_occurrences', calculate_num_previous_occurrences),
    ]
    
    for feature_name, func in feature_functions:
        print(f"  Calculating {feature_name}...")
        df = func(df)
        print(f"  {feature_name.capitalize()} calculated")

    # 5. Drop intermediate columns that were used to create variant features
    columns_to_drop = [NEWLY_INFECTED_7D_SUM_COL, NEWLY_INFECTED_7D_SUM_NORM_COL]
    existing_cols_to_drop = [col for col in columns_to_drop if col in df.columns]
    if existing_cols_to_drop:
        df = df.drop(columns=existing_cols_to_drop)
        print(f"  Dropped intermediate columns: {existing_cols_to_drop}")

    # 6. Save features to CSV
    if not VARIANT_FEATURES_PATH.exists():
        VARIANT_FEATURES_PATH.mkdir(parents=True, exist_ok=True)
    print(f"  Saving features to {output_path.name}...")
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} feature records to {output_path.name}")
    
    return df

def run_feature_engineering():
    """
    Main function to run the feature engineering pipeline for all regional levels.
    """
    
    regional_files = {
        'state': (VARIANT_AGGREGATED_DIR / STATE_AGGREGATED_VARIANT_DATA_FILENAME, VARIANT_FEATURES_PATH / STATE_FEATURES_FILENAME),
        'amr': (VARIANT_AGGREGATED_DIR / AMR_AGGREGATED_VARIANT_DATA_FILENAME, VARIANT_FEATURES_PATH / AMR_FEATURES_FILENAME),
        'ror': (VARIANT_AGGREGATED_DIR / ROR_AGGREGATED_VARIANT_DATA_FILENAME, VARIANT_FEATURES_PATH / ROR_FEATURES_FILENAME),
        'county': (VARIANT_AGGREGATED_DIR / COUNTY_AGGREGATED_VARIANT_DATA_FILENAME, VARIANT_FEATURES_PATH / COUNTY_FEATURES_FILENAME),
        'country': (VARIANT_AGGREGATED_DIR / COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME, VARIANT_FEATURES_PATH / COUNTRY_FEATURES_FILENAME),
    }
    
    print(f"\nProcessing {len(regional_files)} regional levels...")
    for level, (input_path, output_path) in tqdm(regional_files.items(), desc="Regional levels"):
        if input_path.exists():
            generate_features_for_level(input_path, output_path, VARIANT_FEATURE_WINDOW_SIZE, region_code=level)
        else:
            print(f"Warning: Input file for {level} level not found at {input_path}, skipping.")

if __name__ == "__main__":
    run_feature_engineering()


# %%
