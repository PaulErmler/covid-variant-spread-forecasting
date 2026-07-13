import polars as pl
import sys
from pathlib import Path
from tqdm import tqdm
from datetime import timedelta

# Add project root to path for imports
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))

from config import (
    VARIANT_FEATURES_PATH,
    VARIANT_FEATURES_LAGGED_PATH,
    COUNTY_FEATURES_FILENAME,
    AMR_FEATURES_FILENAME,
    ROR_FEATURES_FILENAME,
    STATE_FEATURES_FILENAME,
    COUNTRY_FEATURES_FILENAME,
    CALENDAR_YEAR_WEEK_COL,
    LINEAGE_COL,
    NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL,
    MAX_AND_TIME_SINCE_MAX_COLUMNS,
)

LAG_WINDOW = 8

FEATURES_TO_LAG = [
    'proportion',
    'proportion_logit',
    'prevalence',
    'region_variant_count',
    NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL
]

DEFAULT_FILL_VALUES = {
    'proportion_logit': 0.0,  # neutral fill for absent lagged variant (logit 0 = p 0.5)
}


def generate_lagged_features_shift(input_path, output_path, lag_window=LAG_WINDOW):
    """
    Generates lags using Polars Window functions and date logic, 
    matching the column ordering and schema of the Pandas script.
    
    Note: max_* and time_since_max_* columns are explicitly excluded from lagging
    as they represent cumulative historical information.
    """
    
    lf = pl.scan_csv(input_path)

    schema_keys = lf.collect_schema().names()
    # max and time_since_max columns must not be lagged
    available_features = [
        f for f in FEATURES_TO_LAG 
        if f in schema_keys and f not in MAX_AND_TIME_SINCE_MAX_COLUMNS
    ]
    
    if not available_features:
        print(f"  Warning: No target features found in {input_path.name}")
        return

    # Grouping keys: region + lineage
    region_candidates = ['region', 'region_id', 'county_id', 'amr_id', 'ror_id', 'state_id']
    region_col = 'region'

    if not region_col:
        # Fallback to 'region' to match Pandas assumption if no other ID found
        if 'region' in schema_keys:
             region_col = 'region'
        else:
             raise ValueError(f"Could not identify a suitable region column in {input_path.name}")
        
    group_cols = [region_col, LINEAGE_COL]
    
    # Date column renamed to 'date' to match Pandas output
    lf = lf.with_columns(
        (pl.col(CALENDAR_YEAR_WEEK_COL) + "-1")
        .str.to_date(format="%G-%V-%u", strict=False)
        .alias("date")
    )
    
    # Sort is critical for Polars shift
    lf = lf.sort(group_cols + ["date"])

    expressions = []
    # Generated column names, kept for reordering later
    lagged_cols_map = {feat: [] for feat in available_features}

    def get_fill_value(col_name):
        return DEFAULT_FILL_VALUES.get(col_name, 0.0)

    # Lag (minus) expressions
    for i in range(1, lag_window + 1):
        suffix = f"_minus_{i}"
        target_delta = timedelta(weeks=i)
        
        for feat in available_features:
            shifted_val = pl.col(feat).shift(i).over(group_cols)
            shifted_date = pl.col("date").shift(i).over(group_cols)
            
            valid_lag = (pl.col("date") - shifted_date) == target_delta
            
            expr_alias = f"{feat}{suffix}"
            expr = (
                pl.when(valid_lag)
                .then(shifted_val)
                .otherwise(None)
                .fill_null(get_fill_value(feat))
                .alias(expr_alias)
            )
            expressions.append(expr)
            lagged_cols_map[feat].append(expr_alias)

    # Lead (plus) expressions
    for i in range(1, lag_window + 1):
        suffix = f"_plus_{i}"
        target_delta = timedelta(weeks=i)
        
        for feat in available_features:
            shifted_val = pl.col(feat).shift(-i).over(group_cols)
            shifted_date = pl.col("date").shift(-i).over(group_cols)
            
            valid_lead = (shifted_date - pl.col("date")) == target_delta
            
            expr_alias = f"{feat}{suffix}"
            expr = (
                pl.when(valid_lead)
                .then(shifted_val)
                .otherwise(None)
                .fill_null(get_fill_value(feat))
                .alias(expr_alias)
            )
            expressions.append(expr)
            lagged_cols_map[feat].append(expr_alias)

    lf = lf.with_columns(expressions)

    # Reorder into feature-centric grouping to match Pandas output
    all_columns = lf.collect_schema().names()
    key_cols = [c for c in all_columns if c not in available_features and c not in [item for sublist in lagged_cols_map.values() for item in sublist]]
    
    ordered_cols = []

    # Key columns first; place 'date' explicitly to keep it
    ordered_cols.extend(c for c in key_cols if c != 'date')
    ordered_cols.append('date')

    # Then each feature with its lags/leads grouped together
    for feat in available_features:
        if feat in all_columns:
            ordered_cols.append(feat)
            
            # Minus columns in descending order: _minus_8 down to _minus_1
            for i in range(lag_window, 0, -1):
                col_name = f"{feat}_minus_{i}"
                if col_name in lagged_cols_map[feat]:
                    ordered_cols.append(col_name)

            # Plus columns in ascending order: _plus_1 up to _plus_8
            for i in range(1, lag_window + 1):
                col_name = f"{feat}_plus_{i}"
                if col_name in lagged_cols_map[feat]:
                    ordered_cols.append(col_name)

    # Any remaining columns not explicitly ordered (e.g. intermediate metrics)
    remaining_cols = [col for col in all_columns if col not in ordered_cols]
    ordered_cols.extend(remaining_cols)

    lf = lf.select(ordered_cols)

    with pl.StringCache():
        print(f"  Streaming process to {output_path}...")
        lf.sink_csv(output_path)


def run_variant_lagged_features():
    files_to_process = [
        (STATE_FEATURES_FILENAME, "State"),
        (AMR_FEATURES_FILENAME, "AMR"),
        (ROR_FEATURES_FILENAME, "ROR"),
        (COUNTY_FEATURES_FILENAME, "County"),
        (COUNTRY_FEATURES_FILENAME, "Country")
    ]
    
    VARIANT_FEATURES_LAGGED_PATH.mkdir(parents=True, exist_ok=True)
    
    for filename, label in tqdm(files_to_process, desc="Processing files"):
        input_path = VARIANT_FEATURES_PATH / filename
        if not input_path.exists():
            print(f"Skipping {label}: {input_path} does not exist.")
            continue
            
        output_path = VARIANT_FEATURES_LAGGED_PATH / filename
        
        try:
            generate_lagged_features_shift(input_path, output_path)
            print("  Done.")
        except Exception as e:
            print(f"  Error processing {label}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    run_variant_lagged_features()